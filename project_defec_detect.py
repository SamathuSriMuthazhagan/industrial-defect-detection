import cv2

img = cv2.imread("sample.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (7,7), 0)

thresh = cv2.adaptiveThreshold(
    blur, 255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY_INV,
    15, 5
)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

defect_found = False

for cnt in contours:
    area = cv2.contourArea(cnt)

    if area > 500:    # MINIMUM defect size
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,0,255), 2)
        cv2.putText(img, f"Area: {int(area)}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        defect_found = True

# Final result display (OK/NG)
if defect_found:
    cv2.putText(img, "RESULT: NG", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
else:
    cv2.putText(img, "RESULT: OK", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)

cv2.imshow("Defect", img)
cv2.imshow("Mask", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()
