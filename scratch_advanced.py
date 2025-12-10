import cv2
import numpy as np

# Load Image
img = cv2.imread("/Users/samathusrimuthazhagan/Downloads/scratched.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)

# Laplacian filter for fine scratches
laplacian = cv2.Laplacian(blur, cv2.CV_64F)
laplacian = np.uint8(np.absolute(laplacian))

# Sobel filters
sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.magnitude(sobelx, sobely)
sobel = np.uint8(sobel)

# Combine Sobel & Laplacian
combined = cv2.addWeighted(sobel, 0.6, laplacian, 0.4, 0)

# Threshold for scratch highlight
_, thresh = cv2.threshold(combined, 25, 255, cv2.THRESH_BINARY)

# Morphology to clean noise
kernel = np.ones((3,3), np.uint8)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_DILATE, kernel)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 80:
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,0,255), 2)

cv2.putText(img, "Advanced Scratch Detection", (20,40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

cv2.imshow("Original", img)
cv2.imshow("Combined Edge", combined)
cv2.imshow("Scratch Mask", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()
