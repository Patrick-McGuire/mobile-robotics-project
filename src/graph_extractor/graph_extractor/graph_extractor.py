import cv2 as cv
import numpy as np



img = cv.imread("terrain_tex.jpg")
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)


ret, img = cv.threshold(gray, 127, 255, cv.THRESH_BINARY)

k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
img = cv.morphologyEx(img, cv.MORPH_OPEN, k)

kernel = np.ones((7,7), np.uint8)
img = cv.dilate(img, kernel, iterations=2)









small = cv.resize(img, None, fx=0.2, fy=0.2, interpolation=cv.INTER_AREA)
cv.imshow("mask", small)
cv.waitKey(0)
cv.destroyAllWindows()
