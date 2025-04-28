import cv2
import mediapipe as mp
import numpy as np

# Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Fungsi menghitung jarak dalam 3D
def calculate_distance_3d(p1, p2):
    """Menghitung jarak Euclidean antara dua titik 3D."""
    return abs(np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2 + (p1[2] - p2[2])**2))

def main():
    cap = cv2.VideoCapture(0)  # Menggunakan kamera utama
    scaling_factor = 50  # Faktor kalibrasi jarak (disesuaikan)

    print("Enter to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        # Mirror frame untuk kenyamanan pengguna
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Proses frame dengan MediaPipe Hands
        result = hands.process(rgb_frame)

        # Variabel untuk menyimpan koordinat tangan
        index_tip_coords = []

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                # Gambar landmarks tangan
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Ambil koordinat ujung telunjuk (INDEX_FINGER_TIP)
                index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                x, y, z = index_tip.x, index_tip.y, index_tip.z
                index_tip_coords.append((x, y, z))

        # Jika dua titik jari telunjuk terdeteksi, hitung jarak
        if len(index_tip_coords) == 2:
            p1, p2 = index_tip_coords
            distance_3d = calculate_distance_3d(p1, p2)  # Jarak relatif 3D

            # Konversi jarak ke satuan cm dengan faktor kalibrasi
            actual_distance_cm = distance_3d * scaling_factor

            # Pastikan jarak positif
            actual_distance_cm = abs(actual_distance_cm)

            # Tampilkan jarak dalam cm pada layar
            cv2.putText(frame, f"Jarak: {actual_distance_cm:.2f} cm",
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Tampilkan frame
        cv2.imshow('Akurasi Jarak Jari', frame)

        # Keluar dengan tombol 'enter'
        if cv2.waitKey(1) & 0xFF == 13:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
