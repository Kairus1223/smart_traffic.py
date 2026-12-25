import random
import cv2
import numpy as np

W, H = 900, 600
CX, CY = W // 2, H // 2
ROAD = 140          
STOP = 100          
CAR_L, CAR_W = 34, 20
LANE = 35           
FPS = 30
MIN_GREEN, MAX_GREEN, YELLOW = 4.0, 10.0, 3.0
SPAWN_P = 0.02      
ZONE = 260          

cars = []
green = 0         
yellow = False
phase_t = 0.0


def rand_color():
    px = np.uint8([[[random.randint(0, 179), 255, 255]]])
    b, g, r = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0][0]
    return int(b), int(g), int(r)


def spawn():
    for d in (0, 1):
        if random.random() < SPAWN_P and not any(
            c["dir"] == d and c["pos"] < CAR_L + 15 for c in cars
        ):
            cars.append({"dir": d, "pos": -CAR_L,
                         "v": random.uniform(2.5, 3.5), "color": rand_color()})


def move():
    stop_line = {0: CX - STOP, 1: CY - STOP}
    for d in (0, 1):
        lane = sorted((c for c in cars if c["dir"] == d), key=lambda c: c["pos"])
        ahead = None
        for c in reversed(lane):
            limit = (W if d == 0 else H) + CAR_L
            if (d != green or yellow) and c["pos"] <= stop_line[d]:
                limit = min(limit, stop_line[d])
            if ahead is not None:
                limit = min(limit, ahead["pos"] - CAR_L - 8)
            c["pos"] = min(c["pos"] + c["v"], limit)
            ahead = c
    cars[:] = [c for c in cars if c["pos"] < (W if c["dir"] == 0 else H) + CAR_L]


def draw_scene():
    img = np.full((H, W, 3), (50, 70, 50), np.uint8)
    cv2.rectangle(img, (0, CY - ROAD // 2), (W, CY + ROAD // 2), (70, 70, 70), -1)
    cv2.rectangle(img, (CX - ROAD // 2, 0), (CX + ROAD // 2, H), (70, 70, 70), -1)
    for x in range(0, W, 40):
        if abs(x - CX) > ROAD // 2:
            cv2.rectangle(img, (x, CY - 2), (x + 20, CY + 2), (200, 200, 200), -1)
    for y in range(0, H, 40):
        if abs(y - CY) > ROAD // 2:
            cv2.rectangle(img, (CX - 2, y), (CX + 2, y + 20), (200, 200, 200), -1)
    cv2.rectangle(img, (CX - STOP - 4, CY), (CX - STOP, CY + ROAD // 2), (230, 230, 230), -1)
    cv2.rectangle(img, (CX - ROAD // 2, CY - STOP - 4), (CX, CY - STOP), (230, 230, 230), -1)
    for c in cars:
        p = int(c["pos"])
        if c["dir"] == 0:
            y = CY + LANE - CAR_W // 2
            cv2.rectangle(img, (p - CAR_L, y), (p, y + CAR_W), c["color"], -1)
        else:
            x = CX - LANE - CAR_W // 2
            cv2.rectangle(img, (x, p - CAR_L), (x + CAR_W, p), c["color"], -1)
    return img


def detect(scene):
    hsv = cv2.cvtColor(scene, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 90, 90), (179, 255, 255))
    counts = [0, 0]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for ct in contours:
        if not 200 < cv2.contourArea(ct) < 2500:
            continue
        m = cv2.moments(ct)
        x, y = m["m10"] / m["m00"], m["m01"] / m["m00"]
        if CX - STOP - ZONE < x < CX - STOP and CY < y < CY + ROAD // 2:
            counts[0] += 1
        elif CX - ROAD // 2 < x < CX and CY - STOP - ZONE < y < CY - STOP:
            counts[1] += 1
    return counts


def control(counts):
    global green, yellow, phase_t
    phase_t += 1 / FPS
    if yellow:
        if phase_t >= YELLOW:
            green, yellow, phase_t = 1 - green, False, 0.0
    else:
        other = 1 - green
        if (phase_t >= MIN_GREEN and counts[other] > counts[green]) or (
            phase_t >= MAX_GREEN and counts[other] > 0
        ):
            yellow, phase_t = True, 0.0


def overlay(img, counts):
    cv2.rectangle(img, (CX - STOP - ZONE, CY), (CX - STOP, CY + ROAD // 2), (255, 150, 0), 1)
    cv2.rectangle(img, (CX - ROAD // 2, CY - STOP - ZONE), (CX, CY - STOP), (255, 150, 0), 1)
    for d, (x, y) in enumerate([(CX - STOP - 25, CY - ROAD // 2 - 25),
                                (CX + ROAD // 2 + 25, CY - STOP - 25)]):
        if yellow and d == green:
            col = (0, 220, 255)
        else:
            col = (0, 200, 0) if d == green else (0, 0, 220)
        cv2.circle(img, (x, y), 14, col, -1)
    cv2.putText(img, f"queue  H:{counts[0]}  V:{counts[1]}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    state = "YELLOW" if yellow else ("GREEN: H" if green == 0 else "GREEN: V")
    cv2.putText(img, state, (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def main():
    cv2.namedWindow("Smart Traffic Light")
    while True:
        spawn()
        scene = draw_scene()
        counts = detect(scene)   # контроллер видит пиксели
        control(counts)
        move()
        overlay(scene, counts)
        cv2.imshow("Smart Traffic Light", scene)
        if cv2.waitKey(int(1000 / FPS)) & 0xFF == 27:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
