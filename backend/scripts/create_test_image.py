from PIL import Image, ImageDraw
import numpy as np

def create_test_image():
    # Create a 224x224 RGB image (random noise or pattern)
    array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    image = Image.fromarray(array)
    
    # Add some text or shapes to make it look like a "microstructure"
    draw = ImageDraw.Draw(image)
    draw.ellipse((50, 50, 150, 150), fill=(100, 100, 100))
    
    image.save("test_fsw.png")
    print("Created test_fsw.png")

if __name__ == "__main__":
    create_test_image()
