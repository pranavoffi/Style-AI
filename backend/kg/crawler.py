"""
crawler.py
----------
Web crawler for fashion products from Myntra, Flipkart, and Amazon India.

Features:
- Playwright + BeautifulSoup for web scraping
- Random user agents and delays to avoid blocking
- Caches results to disk with 6-hour TTL
- Extracts structured product data including real CDN URLs

Dependencies:
    pip install playwright beautifulsoup4 httpx
    playwright install chromium

Usage:
    crawler = FashionCrawler()
    products = crawler.crawl_all()
    crawler.save_crawled_products(products)
"""

import json
import logging
import os
import random
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

# Try to import Playwright - it's optional but recommended
try:
    from playwright.async_api import async_playwright, Playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False
    logging.warning("Playwright not available. Using httpx only.")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
CACHE_DIR = Path("data/kg_seed")
CRAWLED_FILE = CACHE_DIR / "crawled_products.json"
CACHE_TTL_HOURS = 6

# User agents for rotation
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.1 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
]


@dataclass
class CrawledProduct:
    """Product scraped from e-commerce site."""
    # Required fields (no defaults) - must come first
    id: str
    name: str
    brand: str
    price: float
    image_url: str
    product_url: str
    platform: str
    category: str
    
    # Optional fields with defaults - come after required
    original_price: Optional[float] = None
    discount: Optional[float] = None
    fabric: str = ""
    occasion_tags: List[str] = None
    rating: float = 0.0
    review_count: int = 0
    colors: List[str] = None
    sizes: List[str] = None
    description: str = ""
    crawled_at: str = ""
    
    def __post_init__(self):
        if self.occasion_tags is None:
            self.occasion_tags = []
        if self.colors is None:
            self.colors = []
        if self.sizes is None:
            self.sizes = []
        if not self.crawled_at:
            self.crawled_at = datetime.now().isoformat()
    
    def to_dict(self) -> dict:
        return asdict(self)


class FashionCrawler:
    """
    Web crawler for fashion products from Indian e-commerce sites.
    
    Features:
    - Rotates user agents
    - Adds random delays between requests
    - Caches results with TTL
    - Gracefully handles failures per platform
    """
    
    def __init__(self, cache_ttl_hours: int = CACHE_TTL_HOURS):
        self.cache_ttl_hours = cache_ttl_hours
        self.products: List[CrawledProduct] = []
        self.playwright: Optional[Playwright] = None
        self.browser = None
        
        # Ensure cache directory exists
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    def _get_random_ua(self) -> str:
        """Get random user agent."""
        return random.choice(USER_AGENTS)
    
    def _random_delay(self, min_sec: float = 1.5, max_sec: float = 3.5):
        """Add random delay between requests."""
        delay = random.uniform(min_sec, max_sec)
        logger.debug(f"Sleeping {delay:.2f}s...")
        time.sleep(delay)
    
    async def _init_playwright(self):
        """Initialize Playwright with stealth mode."""
        if not PLAYWRIGHT_AVAILABLE:
            return None
        
        try:
            self.playwright = await async_playwright().start()
            
            # Create browser with stealth settings
            self.browser = await self.playwright.chromium.launch(
                headless=True,
                args=[
                    '--disable-blink-features=AutomationControlled',
                    '--disable-dev-shm-usage',
                    '--no-sandbox',
                ]
            )
            
            # Create context with custom user agent
            context = await self.browser.new_context(
                user_agent=self._get_random_ua(),
                viewport={"width": 1920, "height": 1080},
            )
            
            # Add script to remove webdriver fingerprint
            await context.add_init_script("""
                Object.defineProperty(navigator, 'webdriver', {
                    get: () => undefined
                });
                window.navigator.chrome = {
                    runtime: {}
                };
            """)
            
            return context
        except Exception as e:
            logger.warning(f"Failed to initialize Playwright: {e}")
            return None
    
    async def _close_playwright(self):
        """Close Playwright."""
        if hasattr(self, 'browser') and self.browser:
            try:
                await self.browser.close()
            except:
                pass
        if hasattr(self, 'playwright') and self.playwright:
            try:
                await self.playwright.stop()
            except:
                pass
    
    def _is_cache_valid(self) -> bool:
        """Check if cached data is still valid."""
        if not CRAWLED_FILE.exists():
            return False
        
        try:
            mtime = datetime.fromtimestamp(CRAWLED_FILE.stat().st_mtime)
            age = datetime.now() - mtime
            return age < timedelta(hours=self.cache_ttl_hours)
        except:
            return False
    
    def load_cached_products(self) -> List[CrawledProduct]:
        """Load products from cache if valid."""
        if not self._is_cache_valid():
            return []
        
        try:
            with open(CRAWLED_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                products = [CrawledProduct(**p) for p in data]
                logger.info(f"Loaded {len(products)} products from cache")
                return products
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return []
    
    def save_crawled_products(self, products: List[CrawledProduct]):
        """Save crawled products to cache."""
        try:
            data = [p.to_dict() for p in products]
            with open(CRAWLED_FILE, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved {len(products)} products to cache")
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
    
    # ─────────────────────────────────────────
    # Myntra Crawler
    # ─────────────────────────────────────────
    
    def _crawl_myntra_listing(self, category: str = "women-kurtas") -> List[Dict]:
        """Crawl Myntra product listing page."""
        products = []
        
        # Use httpx for initial listing (no browser needed)
        headers = {
            "User-Agent": self._get_random_ua(),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
        }
        
        url = f"https://www.myntra.com/{category}"
        
        try:
            response = httpx.get(url, headers=headers, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Find product links
            product_links = []
            for a in soup.select('a[href*="/"]'):
                href = a.get('href', '')
                if '/shop/' in href or '/product/' in href:
                    full_url = f"https://www.myntra.com{href}" if not href.startswith('http') else href
                    if full_url not in product_links:
                        product_links.append(full_url)
            
            # Take first 20 products
            product_links = list(set(product_links))[:20]
            
            logger.info(f"Found {len(product_links)} Myntra product links")
            
            # Crawl individual product pages
            for i, link in enumerate(product_links[:10]):  # Limit to 10 for speed
                try:
                    product = self._crawl_myntra_product(link)
                    if product:
                        products.append(product)
                    self._random_delay()
                except Exception as e:
                    logger.warning(f"Failed to crawl Myntra product {link}: {e}")
                    
        except Exception as e:
            logger.error(f"Failed to crawl Myntra listing: {e}")
        
        return products
    
    def _crawl_myntra_product(self, url: str) -> Optional[CrawledProduct]:
        """Crawl individual Myntra product page."""
        
        if PLAYWRIGHT_AVAILABLE and not self.browser:
            context = self._init_playwright()
            if not context:
                return None
        else:
            context = None
        
        try:
            headers = {
                "User-Agent": self._get_random_ua(),
            }
            
            if context:
                page = context.new_page()
                page.goto(url, wait_until="networkidle", timeout=30000)
                
                # Extract __myx.pdpData
                pdp_data = None
                try:
                    pdp_data = page.evaluate("window.__myx && window.__myx.pdpData")
                except:
                    pass
                
                if not pdp_data:
                    try:
                        pdp_data = page.evaluate("window.pdpData")
                    except:
                        pass
                
                page.close()
                
                if pdp_data:
                    return self._parse_myntra_pdp(pdp_data, url)
            
            # Fallback to httpx
            response = httpx.get(url, headers=headers, timeout=30)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Try to find JSON-LD or script data
            for script in soup.find_all('script'):
                text = script.string or ''
                if '__myx' in text or 'pdpData' in text:
                    # Try to extract JSON
                    import re
                    match = re.search(r'pdpData\s*=\s*({.*?});', text)
                    if match:
                        import json
                        try:
                            pdp_data = json.loads(match.group(1))
                            return self._parse_myntra_pdp(pdp_data, url)
                        except:
                            pass
            
            # Fallback: basic scraping
            return self._parse_myntra_basic(soup, url)
            
        except Exception as e:
            logger.warning(f"Failed to crawl Myntra product {url}: {e}")
            return None
    
    def _parse_myntra_pdp(self, data: Dict, url: str) -> Optional[CrawledProduct]:
        """Parse Myntra PDP JSON data."""
        try:
            product_info = data.get('product', data)
            
            # Get images - try multiple sources
            image_url = ""
            images = product_info.get('media', {}).get('altImages', [])
            if images:
                # Get the largest image
                if isinstance(images[0], dict):
                    image_url = images[0].get('src', images[0].get('imageURL', ''))
                else:
                    image_url = images[0]
            
            # Get more images if available
            all_images = []
            for img in images[:5]:
                if isinstance(img, dict):
                    src = img.get('src', img.get('imageURL', ''))
                    if src:
                        # Convert to high-res URL
                        src = src.replace('q_lt=50', 'q_lt=85')
                        all_images.append(src)
                elif isinstance(img, str):
                    all_images.append(img)
            
            name = product_info.get('name', product_info.get('productName', ''))
            brand = product_info.get('brand', product_info.get('brandName', ''))
            
            # Get price
            price = product_info.get('price', product_info.get('sp', 0))
            original_price = product_info.get('originalPrice', product_info.get('mrp', price))
            discount = product_info.get('discount', product_info.get('discountPercentage', 0))
            
            # Get rating
            rating = float(product_info.get('rating', 0))
            review_count = int(product_info.get('ratingCount', 0))
            
            # Get category and tags
            category = product_info.get('category', '')
            tags = product_info.get('tags', [])
            
            # Get colors
            color_data = product_info.get('colors', [])
            colors = []
            if isinstance(color_data, list):
                for c in color_data:
                    if isinstance(c, dict):
                        colors.append(c.get('colorName', ''))
                    elif isinstance(c, str):
                        colors.append(c)
            
            # Generate ID
            product_id = f"myntra_{product_info.get('id', hash(url) % 100000)}"
            
            return CrawledProduct(
                id=product_id,
                name=name,
                brand=brand,
                price=float(price),
                image_url=image_url,
                product_url=url,
                platform="Myntra",
                category=category,
                original_price=float(original_price) if original_price else None,
                discount=float(discount) if discount else None,
                occasion_tags=tags,
                rating=rating,
                review_count=review_count,
                colors=colors,
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse Myntra PDP: {e}")
            return None
    
    def _parse_myntra_basic(self, soup: BeautifulSoup, url: str) -> Optional[CrawledProduct]:
        """Basic Myntra parsing fallback."""
        try:
            # Get title
            title = soup.select_one('h1[class*="title"]')
            if not title:
                title = soup.select_one('title')
            
            name = title.get_text(strip=True) if title else "Unknown"
            
            # Get brand
            brand = ""
            brand_el = soup.select_one('a[class*="brand"]')
            if brand_el:
                brand = brand_el.get_text(strip=True)
            
            # Get price
            price = 0
            price_el = soup.select_one('[class*="price"]')
            if price_el:
                price_text = price_el.get_text(strip=True)
                import re
                match = re.search(r'[\d,]+', price_text.replace(',', ''))
                if match:
                    price = float(match.group())
            
            # Get image
            image_url = ""
            img_el = soup.select_one('img[class*="product"]')
            if img_el:
                image_url = img_el.get('src', img_el.get('data-src', ''))
            
            product_id = f"myntra_{hash(url) % 100000}"
            
            return CrawledProduct(
                id=product_id,
                name=name,
                brand=brand,
                price=price,
                image_url=image_url,
                product_url=url,
                platform="Myntra",
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse Myntra basic: {e}")
            return None
    
    # ─────────────────────────────────────────
    # Flipkart Crawler
    # ─────────────────────────────────────────
    
    def _crawl_flipkart(self, category: str = "kurta-women") -> List[CrawledProduct]:
        """Crawl Flipkart for fashion products."""
        products = []
        
        headers = {
            "User-Agent": self._get_random_ua(),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }
        
        url = f"https://www.flipkart.com/search?q={category}&otracker=search"
        
        try:
            response = httpx.get(url, headers=headers, timeout=30)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Find product elements
            product_cards = soup.select('a[class*="_1fQZEK"]')  # Product card class
            
            for card in product_cards[:15]:
                try:
                    product = self._parse_flipkart_card(card)
                    if product:
                        products.append(product)
                except Exception as e:
                    logger.warning(f"Failed to parse Flipkart card: {e}")
            
            # Also try alternative selectors
            if not products:
                product_cards = soup.select('div[class*="_2kHMt"]')
                for card in product_cards[:15]:
                    try:
                        product = self._parse_flipkart_card(card)
                        if product:
                            products.append(product)
                    except Exception as e:
                        logger.warning(f"Failed to parse Flipkart card: {e}")
            
            logger.info(f"Crawled {len(products)} Flipkart products")
            
        except Exception as e:
            logger.error(f"Failed to crawl Flipkart: {e}")
        
        return products
    
    def _parse_flipkart_card(self, card, base_url: str = "https://www.flipkart.com") -> Optional[CrawledProduct]:
        """Parse Flipkart product card."""
        try:
            # Get link
            link = card.get('href') or card.get('data-href')
            if not link:
                link = card.select_one('a')
                if link:
                    link = link.get('href')
            
            if not link:
                return None
            
            product_url = link if link.startswith('http') else f"{base_url}{link}"
            
            # Get name
            title_el = card.select_one('a[class*="_1fQZEK"]') or card.select_one('[class*="title"]')
            if not title_el:
                title_el = card.select_one('img')
            
            name = title_el.get('title', '') or title_el.get_text(strip=True) if title_el else ""
            
            # Get image
            img_el = card.select_one('img')
            image_url = ""
            if img_el:
                image_url = img_el.get('src') or img_el.get('data-src', '')
                # Get higher res
                image_url = image_url.replace('cdn-images-2', 'cdn-images-1')
                image_url = image_url.replace('150/', '500/')
            
            # Get brand from name
            brand = ""
            if name:
                parts = name.split()
                if len(parts) > 1:
                    brand = parts[0]
            
            # Get price
            price = 0
            price_el = card.select_one('[class*="price"]')
            if not price_el:
                price_el = card.select_one('div[class*="_30jeq3"]')
            if price_el:
                price_text = price_el.get_text(strip=True)
                import re
                match = re.search(r'[\d,]+', price_text.replace(',', ''))
                if match:
                    price = float(match.group())
            
            # Get rating
            rating = 0.0
            rating_el = card.select_one('[class*="rating"]')
            if rating_el:
                try:
                    rating = float(rating_el.get_text(strip=True).split()[0])
                except:
                    pass
            
            # Get reviews
            review_count = 0
            if rating_el:
                import re
                match = re.search(r'\((\d+)\s*reviews?\)', rating_el.get_text())
                if match:
                    review_count = int(match.group(1))
            
            product_id = f"flipkart_{hash(product_url) % 100000}"
            
            return CrawledProduct(
                id=product_id,
                name=name or "Unknown",
                brand=brand,
                price=price,
                image_url=image_url,
                product_url=product_url,
                platform="Flipkart",
                rating=rating,
                review_count=review_count,
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse Flipkart card: {e}")
            return None
    
    # ─────────────────────────────────────────
    # Amazon Crawler
    # ─────────────────────────────────────────
    
    def _crawl_amazon(self, category: str = "women-kurtas") -> List[CrawledProduct]:
        """Crawl Amazon India for fashion products."""
        products = []
        
        context = None
        if PLAYWRIGHT_AVAILABLE:
            context = self._init_playwright()
        
        if not context:
            logger.warning("Playwright not available for Amazon crawling")
            return products
        
        url = f"https://www.amazon.in/s?k={category}&crid=123456789"
        
        try:
            page = context.new_page()
            
            # Navigate and wait for products
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(2000)  # Wait for JS
            
            # Try to scroll to load more
            page.evaluate("window.scrollTo(0, document.body.scrollHeight / 2)")
            page.wait_for_timeout(1000)
            
            # Get product cards
            product_elements = page.query_selector_all('div[data-component-type="s-search-result"]')
            
            for el in product_elements[:15]:
                try:
                    product = self._parse_amazon_product(el)
                    if product:
                        products.append(product)
                except Exception as e:
                    logger.warning(f"Failed to parse Amazon product: {e}")
            
            page.close()
            
            logger.info(f"Crawled {len(products)} Amazon products")
            
        except Exception as e:
            logger.error(f"Failed to crawl Amazon: {e}")
        
        return products
    
    def _parse_amazon_product(self, element) -> Optional[CrawledProduct]:
        """Parse Amazon product element."""
        try:
            # Try to get product URL
            link_el = element.query_selector('a[class*="a-link-normal"]')
            product_url = ""
            if link_el:
                product_url = link_el.get_attribute('href')
                if product_url:
                    product_url = f"https://www.amazon.in{product_url}"
            
            # Get name
            name_el = element.query_selector('span[class*="a-text-normal"]')
            name = name_el.inner_text() if name_el else ""
            
            if not name:
                title_el = element.query_selector('h2 a span')
                name = title_el.inner_text() if title_el else ""
            
            # Get image - look in colorImages or main image
            image_url = ""
            img_el = element.query_selector('img[class*="s-image"]')
            if img_el:
                image_url = img_el.get_attribute('src') or img_el.get_attribute('data-old-hi-res') or ""
                # Get high-res version
                if 'images-na' in image_url:
                    image_url = image_url.replace('US40', 'SX500')
            
            # Get brand
            brand_el = element.query_selector('span[class*="a-size-base"]')
            brand = brand_el.inner_text() if brand_el else ""
            
            # Get price
            price = 0
            price_el = element.query_selector('span[class*="a-price-whole"]')
            if price_el:
                try:
                    price_text = price_el.inner_text().replace(',', '')
                    price = float(''.join(filter(str.isdigit, price_text.split('.')[0])))
                except:
                    pass
            
            # Get rating
            rating = 0.0
            rating_el = element.query_selector('span[class*="a-icon-alt"]')
            if rating_el:
                try:
                    rating_text = rating_el.inner_text()
                    rating = float(rating_text.split()[0])
                except:
                    pass
            
            # Get reviews count
            review_count = 0
            review_el = element.query_selector('span[class*="a-size-base"]')
            if review_el:
                import re
                text = review_el.inner_text()
                match = re.search(r'([\d,]+)\s*ratings?', text, re.IGNORECASE)
                if match:
                    review_count = int(match.group(1).replace(',', ''))
            
            product_id = f"amazon_{hash(product_url) % 100000}"
            
            return CrawledProduct(
                id=product_id,
                name=name or "Unknown",
                brand=brand,
                price=price,
                image_url=image_url,
                product_url=product_url,
                platform="Amazon",
                rating=rating,
                review_count=review_count,
            )
            
        except Exception as e:
            logger.warning(f"Failed to parse Amazon product: {e}")
            return None
    
    # ─────────────────────────────────────────
    # Main Crawler
    # ─────────────────────────────────────────
    
    def crawl_all(self) -> List[CrawledProduct]:
        """
        Crawl all platforms and return products.
        
        Returns cached products if valid, otherwise crawls fresh.
        """
        
        # Check cache first
        cached = self.load_cached_products()
        if cached:
            return cached
        
        all_products = []
        
        # Categories to crawl
        categories = {
            "women-kurtas": "kurta",
            "saree-women": "saree", 
            "dresses-women": "dress",
            "jeans-women": "jeans",
            "leggings-women": "leggings",
        }
        
        # Crawl Myntra
        logger.info("Crawling Myntra...")
        try:
            for category, cat_name in list(categories.items())[:2]:
                products = self._crawl_myntra_listing(category)
                for p in products:
                    p.category = cat_name
                all_products.extend(products)
                self._random_delay()
        except Exception as e:
            logger.error(f"Myntra crawling failed: {e}")
        
        # Crawl Flipkart
        logger.info("Crawling Flipkart...")
        try:
            for category, cat_name in list(categories.items())[:2]:
                products = self._crawl_flipkart(category)
                for p in products:
                    p.category = cat_name
                all_products.extend(products)
                self._random_delay()
        except Exception as e:
            logger.error(f"Flipkart crawling failed: {e}")
        
        # Crawl Amazon (requires Playwright)
        if PLAYWRIGHT_AVAILABLE:
            logger.info("Crawling Amazon...")
            try:
                for category, cat_name in list(categories.items())[:2]:
                    products = self._crawl_amazon(category)
                    for p in products:
                        p.category = cat_name
                    all_products.extend(products)
                    self._random_delay()
            except Exception as e:
                logger.error(f"Amazon crawling failed: {e}")
        
        # Deduplicate by name + brand
        seen = set()
        unique_products = []
        for p in all_products:
            key = (p.name.lower().strip(), p.brand.lower().strip())
            if key not in seen and p.price > 0:
                seen.add(key)
                unique_products.append(p)
        
        # Save to cache
        if unique_products:
            self.save_crawled_products(unique_products)
        
    # ─────────────────────────────────────────
    # LIVE SEARCH (Industry Level)
    # ─────────────────────────────────────────
    
    async def live_search(self, query: str, limit: int = 15) -> List[CrawledProduct]:
        """
        Perform a live search on Myntra based on a custom query.
        Returns fresh products including images and pricing.
        """
        logger.info(f"Performing live search for: '{query}'")
        
        # Check cache for this specific query first
        query_slug = query.lower().replace(' ', '_')
        cache_file = CACHE_DIR / f"search_{query_slug}.json"
        
        if cache_file.exists():
            try:
                mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
                if datetime.now() - mtime < timedelta(hours=1):
                    with open(cache_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        return [CrawledProduct(**p) for p in data]
            except:
                pass

        products = []
        context = await self._init_playwright()
        
        if not context:
            logger.warning("Live search failed: Playwright context failed to initialize")
            return []
            
        try:
            page = await context.new_page()
            # Myntra search URL
            search_url = f"https://www.myntra.com/{query.replace(' ', '-')}"
            
            logger.info(f"Navigating to {search_url}")
            await page.goto(search_url, wait_until="domcontentloaded", timeout=45000)
            
            # Wait for data or selectors
            try:
                await page.wait_for_selector('.product-base', timeout=5000)
            except:
                pass
            
            # Extract data from window.__myx.searchData (very reliable)
            raw_data = None
            try:
                raw_data = await page.evaluate("window.__myx && window.__myx.searchData")
            except:
                pass
                
            if raw_data and 'results' in raw_data:
                results = raw_data['results'].get('products', [])
                for p_data in results[:limit]:
                    p_id = f"myntra_{p_data.get('productId')}"
                    image = p_data.get('searchImage', '')
                    if not image.startswith('http'):
                        image = f"https://assets.myntassets.com/{image}"
                    
                    products.append(CrawledProduct(
                        id=p_id,
                        name=p_data.get('productName', ''),
                        brand=p_data.get('brand', ''),
                        price=float(p_data.get('price', 0)),
                        original_price=float(p_data.get('mrp', 0)),
                        image_url=image,
                        product_url=f"https://www.myntra.com/{p_data.get('landingPageUrl')}",
                        platform="Myntra",
                        category=p_data.get('category', ''),
                        rating=float(p_data.get('rating', 0)),
                        review_count=int(p_data.get('ratingCount', 0)),
                    ))
            
            # Final fallback: Manual extraction if JS evaluation fails
            if not products:
                elements = await page.query_selector_all('.product-base')
                for el in elements[:limit]:
                    try:
                        p_name = await (await el.query_selector('.product-product')).inner_text()
                        p_brand = await (await el.query_selector('.product-brand')).inner_text()
                        p_price_raw = await (await el.query_selector('.product-discountedPrice')).inner_text()
                        p_price = float(re.sub(r'[^\d.]', '', p_price_raw))
                        p_img = await (await el.query_selector('img')).get_attribute('src')
                        p_link_el = await el.query_selector('a')
                        p_link = f"https://www.myntra.com/{await p_link_el.get_attribute('href')}"
                        
                        products.append(CrawledProduct(
                            id=f"myntra_manual_{hash(p_link)%100000}",
                            name=p_name,
                            brand=p_brand,
                            price=p_price,
                            image_url=p_img,
                            product_url=p_link,
                            platform="Myntra",
                            category="Fashion"
                        ))
                    except:
                        continue
            
            await page.close()
            
            # Save to cache
            if products:
                with open(cache_file, 'w', encoding='utf-8') as f:
                    json.dump([p.to_dict() for p in products], f, indent=2)
                    
        except Exception as e:
            logger.error(f"Live search exception: {e}")
        finally:
            await self._close_playwright()
            
        return products


# ─────────────────────────────────────────
# Quick Test
# ─────────────────────────────────────────

if __name__ == "__main__":
    import sys
    crawler = FashionCrawler()
    
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "formal blue shirt"
    print(f"\n--- Searching live for: {query} ---")
    
    results = crawler.live_search(query)
    for p in results[:5]:
        print(f"\n[{p.platform}] {p.brand} - {p.name}")
        print(f"Price: ₹{p.price} | URL: {p.product_url[:50]}...")
