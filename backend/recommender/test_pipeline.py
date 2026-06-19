import sys
sys.path.insert(0, '.')

from io import BytesIO
from PIL import Image

print("Step 1: Creating fake session state")
class FakeSession:
    def __init__(self):
        self.data = {}
    def get(self, key, default=None):
        return self.data.get(key, default)
    def __contains__(self, key):
        return key in self.data
    def __setitem__(self, key, val):
        self.data[key] = val

session = FakeSession()

print("Step 2: Creating fake uploaded image")
img = Image.new('RGB', (512, 768), color=(120, 100, 150))
buf = BytesIO()
img.save(buf, format='PNG')
session.data['uploaded_image'] = buf.getvalue()
print(f"  uploaded_image: {len(session.data['uploaded_image'])} bytes OK")

print("Step 3: Creating fake flash card")
class FakeCard:
    product_id = 'test_001'
    name       = 'Anarkali Kurta'
    category   = 'kurta'
    brand      = 'Fabindia'
    pairs_with = []

card = FakeCard()
print(f"  card: {card.name} | {card.category} | {card.brand}")

print("Step 4: Creating SDTryOn instance")
from backend.sd.tryon import SDTryOn
tryon = SDTryOn()
print(f"  device: {tryon.device}")
print(f"  mock: {tryon._loaded}")

print("Step 5: Calling generate_from_session")
try:
    result_img, prompt = tryon.generate_from_session(
        session_state = session,
        flash_card    = card,
        strength      = 0.55,
    )
    print("  generate_from_session returned successfully")
except Exception as e:
    import traceback
    print(f"  FAILED: {e}")
    traceback.print_exc()
    sys.exit(1)

print("Step 6: Saving result image")
out = BytesIO()
result_img.save(out, format='PNG')
print(f"  Result size: {len(out.getvalue())} bytes")
print(f"  Hairstyle: {prompt.hairstyle}")
print(f"  Prompt: {prompt.positive[:200]}")

result_img.save('test_pipeline_output.png')
print("  Saved to test_pipeline_output.png")

print()
print("=" * 50)
print("ALL STEPS PASSED — pipeline works outside Streamlit")
print("The bug is in Streamlit button handling only")
print("=" * 50)