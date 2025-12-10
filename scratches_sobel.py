import cv2
import numpy as np

# Load Image
img = cv2.imread("/Users/samathusrimuthazhagan/Downloads/scratched.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)

# Sobel X & Y
sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)

# Combine
sobel = cv2.magnitude(sobelx, sobely)
sobel = np.uint8(sobel)

# Threshold to highlight strong edges (scratches)
_, thresh = cv2.threshold(sobel, 30, 255, cv2.THRESH_BINARY)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 100:
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,0,255), 2)

cv2.putText(img, "Scratch Detection", (20,40), cv2.FONT_HERSHEY_SIMPLEX,
            1, (0,0,255), 2)

cv2.imshow("Original", img)
cv2.imshow("Scratch Mask", thresh)
cv2.imshow("Sobel Output", sobel)
cv2.waitKey(0)
cv2.destroyAllWindows()
