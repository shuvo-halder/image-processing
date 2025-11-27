import cv2

image = cv2.imread('image.jpg')

height, width = image.shape[:2]
print("Resolution is: ", width, "x",height)

channels = image.shape[2] if len(image.shape) == 3 else 1
print("Number of channels: ", channels)

bit_dipth = image.dtype.itemsize * 8
print("Bit depth per channel: ", bit_dipth)