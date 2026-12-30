import sys

from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

MODEL = "Salesforce/blip-image-captioning-base"


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python caption.py photo.jpg")
    image = Image.open(sys.argv[1]).convert("RGB")
    processor = BlipProcessor.from_pretrained(MODEL)
    model = BlipForConditionalGeneration.from_pretrained(MODEL)
    inputs = processor(image, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=40)
    print(processor.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
