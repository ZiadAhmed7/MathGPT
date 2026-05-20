"""
create_test_image.py

Utility script to generate a high-quality test equation image ("2x+3=7")
using a standard Windows font. Saves it to Data/samples/test_equation.png.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Set paths
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "samples"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "test_equation.png"

# Image size and background
width, height = 450, 100
image = Image.new("RGB", (width, height), color="white")
draw = ImageDraw.Draw(image)

# Load a clean system font
try:
    # Use Arial from standard Windows Fonts
    font = ImageFont.truetype("C:\\Windows\\Fonts\\arial.ttf", 44)
except Exception:
    font = ImageFont.load_default()

# Draw math equation "2x+3=7" with generous letter spacing
text = "2x+3=7"
x_pos = 30
for char in text:
    draw.text((x_pos, 20), char, fill="black", font=font)
    x_pos += 60

# Save the generated test image
image.save(output_path)
print(f"[Success] Generated a mock whiteboard equation image at: {output_path}")
