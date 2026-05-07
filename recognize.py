# import cv2
# import numpy as np
# import face_recognition
# import os

# # Path to images
# path = 'faces'
# images = []
# classNames = []

# # Load images
# for img in os.listdir(path):
#     curImg = cv2.imread(f'{path}/{img}')
#     images.append(curImg)
#     classNames.append(os.path.splitext(img)[0])

# print("Loaded Names:", classNames)

# # Encode faces
# def findEncodings(images):
#     encodeList = []
#     for img in images:
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#         encode = face_recognition.face_encodings(img)[0]
#         encodeList.append(encode)
#     return encodeList

# knownEncodes = findEncodings(images)
# print("Encoding Complete")

# # Start webcam
# cap = cv2.VideoCapture(0)

# while True:
#     success, img = cap.read()

#     if not success:
#         print("Camera error ❌")
#         break

#     # Resize image (faster processing)
#     small_img = cv2.resize(img, (0, 0), None, 0.25, 0.25)
#     small_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)

#     # Detect faces
#     face_locations = face_recognition.face_locations(small_img, model='hog')
#     face_encodes = face_recognition.face_encodings(small_img, face_locations)

#     for encodeFace, faceLoc in zip(face_encodes, face_locations):
#         matches = face_recognition.compare_faces(knownEncodes, encodeFace)
#         faceDis = face_recognition.face_distance(knownEncodes, encodeFace)

#         matchIndex = np.argmin(faceDis)

#         if matches[matchIndex]:
#             name = classNames[matchIndex].upper()
#         else:
#             name = "UNKNOWN"

#         # Scale back up
#         y1, x2, y2, x1 = faceLoc
#         y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

#         # Draw rectangle
#         cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
#         cv2.rectangle(img, (x1, y2-20), (x2, y2), (0, 255, 0), cv2.FILLED)

#         # Put name
#         cv2.putText(img, name, (x1+6, y2-6),
#                     cv2.FONT_HERSHEY_COMPLEX, 0.5, (255,255,255), 2)

#     cv2.imshow("Face Recognition", img)

#     # Press ESC to exit
#     if cv2.waitKey(1) == 27:
#         break

# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# Path to images
path = 'faces'
images = []
classNames = []

# Load images
for img in os.listdir(path):
    curImg = cv2.imread(f'{path}/{img}')
    images.append(curImg)
    classNames.append(os.path.splitext(img)[0])

print("Loaded Names:", classNames)

# Encode faces
def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(img)
        if len(encodings) > 0:
            encodeList.append(encodings[0])
    return encodeList

knownEncodes = findEncodings(images)
print("Encoding Complete")

# Start webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    success, img = cap.read()

    if not success:
        print("Camera error ❌")
        break

    # Resize for speed
    small_img = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    small_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(small_img, model='hog')
    face_encodes = face_recognition.face_encodings(small_img, face_locations)

    # Show face count
    cv2.putText(img, f'Faces: {len(face_locations)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    for encodeFace, faceLoc in zip(face_encodes, face_locations):
        matches = face_recognition.compare_faces(knownEncodes, encodeFace)
        faceDis = face_recognition.face_distance(knownEncodes, encodeFace)

        matchIndex = np.argmin(faceDis)

        # Scale back coordinates
        y1, x2, y2, x1 = faceLoc
        y1, x2, y2, x1 = y1*4, x2*4, y2*4, x1*4

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()

            # Confidence %
            confidence = round((1 - faceDis[matchIndex]) * 100, 2)
            display_name = f"{name} {confidence}%"

            # Face unlock logic (only SRUSHTI allowed)
            if name == "SRUSHTI":
                status = "ACCESS GRANTED"
                color = (0, 255, 0)
            else:
                status = "ACCESS DENIED"
                color = (0, 0, 255)

        else:
            display_name = "UNKNOWN"
            status = "UNKNOWN PERSON"
            color = (0, 0, 255)

            # Save unknown face
            filename = f'unknown_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jpg'
            cv2.imwrite(filename, img)

        # Draw rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(img, (x1, y2-40), (x2, y2), color, cv2.FILLED)

        # Put name
        cv2.putText(img, display_name, (x1+6, y2-20),
                    cv2.FONT_HERSHEY_COMPLEX, 0.5, (255,255,255), 1)

        # Put status
        cv2.putText(img, status, (x1+6, y2-5),
                    cv2.FONT_HERSHEY_COMPLEX, 0.5, (255,255,255), 1)

    cv2.imshow("Smart Face Recognition System", img)

    # Press ESC to exit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()