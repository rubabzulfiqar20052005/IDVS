import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh
face_mesh    = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_head_pose(frame):
    h, w   = frame.shape[:2]
    rgb    = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return "NO_FACE", 0, 0, 0, frame

    lm = result.multi_face_landmarks[0].landmark

    nose_x  = int(lm[4].x   * w)
    nose_y  = int(lm[4].y   * h)
    fore_y  = int(lm[10].y  * h)
    chin_y  = int(lm[152].y * h)
    l_ear_x = int(lm[234].x * w)
    r_ear_x = int(lm[454].x * w)

    face_cx = (l_ear_x + r_ear_x) // 2
    face_cy = (fore_y  + chin_y ) // 2
    face_w  = abs(r_ear_x - l_ear_x)
    face_h  = abs(chin_y  - fore_y)

    if face_w == 0 or face_h == 0:
        return "NO_FACE", 0, 0, 0, frame

    norm_x = (nose_x - face_cx) / face_w
    norm_y = (nose_y - face_cy) / face_h

    X_THRESH = 0.15
    Y_THRESH = 0.15

    if   norm_x < -X_THRESH: direction = "LEFT"
    elif norm_x >  X_THRESH: direction = "RIGHT"
    elif norm_y < -Y_THRESH: direction = "UP"
    elif norm_y >  Y_THRESH: direction = "DOWN"
    else:                     direction = "FORWARD"

    return direction, norm_x, norm_y, 0, frame


def is_distracted(direction):
    return direction not in ["FORWARD", "NO_FACE"]


if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    print("Head Pose Test — Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        direction, nx, ny, _, frame = \
            get_head_pose(frame)

        color  = ((0,255,0) if direction == "FORWARD"
                  else (0,0,255))
        status = ("FOCUSED" if direction == "FORWARD"
                  else "DISTRACTED: " + direction)

        cv2.rectangle(frame,(0,0),(400,80),
                      (0,0,0),-1)
        cv2.putText(frame, status,
                    (10,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, color, 2)
        cv2.putText(frame,
                    f"NormX:{nx:.2f} NormY:{ny:.2f}",
                    (10,70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,(255,255,255),1)

        cv2.imshow("Head Pose Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()