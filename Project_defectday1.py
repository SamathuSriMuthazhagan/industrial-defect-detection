import cv2

# Load product image
img = cv2.imread("/Users/samathusrimuthazhagan/Downloads/FreeVector-Round-Objects-Set.jpg")

# Convert to gray
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Blur to smooth noise
blur = cv2.GaussianBlur(gray, (7,7), 0)

# Adaptive threshold for defect detection
thresh = cv2.adaptiveThreshold(
    blur, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY_INV,
    15, 5
)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw defects
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 200:  # ignore small noise
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,0,255), 2)   # red box defect

cv2.imshow("Original", img)
cv2.imshow("Threshold", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()
