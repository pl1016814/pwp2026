import numpy as np
import cv2
import matplotlib.pyplot as plt

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    cannyProcess = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) #grayscale
    cannyProcess = cv2.GaussianBlur(cannyProcess, (5, 5), 0) #blur based on 5x5 pixel ratio, medium
    cannyProcess = cv2.Canny(cannyProcess, 255, 255) #255 is the highest low and high threshold

    #turns scattered pixels into groups of lines
    #a contour is an array of points/pixels
    #RETR_EXTERNAL gives only OUTER contours (in rectangular box, only the outside edges)
    #CHAIN_APPROX_NONE keeps all edge points
    #hierarchy doesn't do anything don't worry
    contours, hierarchy = cv2.findContours(cannyProcess, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    #contours need to be reshaped because OpenCV has an extra bracket around each point
    #"-1" means it figures out the amount of rows mathematically, and "2" means it will make the array have 2 columns
    points = contours.reshape(-1,2)
    #contour pixel coordinates are integers; however, linefitting needs floats instead of integers
    points = points.astype(np.float32)

    #vx and vy are the angle that the line goes, x0 and y0 are just a point that the line goes through
    #DIST_L2 is the most common OpenCV best-fit algorithm
    vx, vy, x0, y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)

    #frame.shape is normally height, width, and channels, and we only want the first two
    h, w = frame.shape[:2]
    #fitLine gives the variables as numpy arrays, so we have to change them to floats
    vx, vy, x0, y0 = float(vx), float(vy), float(x0), float(y0)
    #length of line makes our drawn line go through the entire image
    length = max(w, h)
    #must be ints because pixels are not floats
    x1 = int(x0 - vx * length)
    y1 = int(y0 - vy * length)
    x2 = int(x0 + vx * length)
    y2 = int(y0 + vy * length)

    cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.imshow('frame', frame)
cap.release()
cv2.destroyAllWindows()
