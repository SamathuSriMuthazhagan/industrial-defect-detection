import cv2
import numpy as np

img = cv2.imread("/Users/samathusrimuthazhagan/Downloads/IMG_20250329_165808.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)

laplacian = cv2.Laplacian(blur, cv2.CV_64F)
laplacian = np.uint8(np.absolute(laplacian))
 
_, thresh = cv2.threshold(laplacian, 25, 255, cv2.THRESH_BINARY)

kernel = np.ones((3,3), np.uint8)
thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

severity = ""
total_area = 0

for cnt in contours:
    area = cv2.contourArea(cnt)

    if area > 80:
        x, y, w, h = cv2.boundingRect(cnt)
        total_area += area
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,0,255), 2)

# Decide severity based on total_area
if total_area < 200:
    severity = "MINOR"
    color = (0,255,0)
elif total_area < 600:
    severity = "MEDIUM"
    color = (0,255,255)
else:
    severity = "CRITICAL - NG"
    color = (0,0,255)

cv2.putText(img, f"SEVERITY: {severity}", (20,50),
            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

cv2.putText(img, f"Total Area: {int(total_area)}", (20,90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

# SAVE OUTPUT IMAGE
cv2.imwrite("defect_result.png", img)

cv2.imshow("Result", img)
cv2.imshow("Mask", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()
