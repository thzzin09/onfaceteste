import os
import sys
import pickle
import numpy as np

# FORÇA O PYTHON A IGNORAR O BUG DE INSTALAÇÃO
os.environ['FACE_RECOGNITION_MODELS_PATH'] = r'c:\Users\Thony\Downloads\onfaceteste\.venv-1\Lib\site-packages\face_recognition_models-master\face_recognition_models-master\face_recognition_models'
sys.path.append(r'c:\Users\Thony\Downloads\onfaceteste\.venv-1\Lib\site-packages')

import cv2
try:
    import face_recognition 
except ImportError:
    print("Erro crítico: Reinicie o VS Code e tente o Play de novo.")
    exit()

# Função para salvar rostos conhecidos
def save_faces():
    with open('faces.pkl', 'wb') as f:
        pickle.dump((rostos_conhecidos, nomes_conhecidos), f)

# Função para encontrar uma câmera disponível
def find_camera():
    for i in range(10):  # Tenta índices de 0 a 9
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.release()
            return i
    return None

# Inicia a captura na câmera disponível
camera_index = find_camera()
if camera_index is None:
    print("Erro: Nenhuma câmera encontrada. Verifique a conexão do dispositivo.")
    exit()
video_capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
print(f"Câmera detectada no índice {camera_index}")

rostos_conhecidos = []
nomes_conhecidos = []

# Carrega rostos salvos se existir
if os.path.exists('faces.pkl'):
    with open('faces.pkl', 'rb') as f:
        rostos_conhecidos, nomes_conhecidos = pickle.load(f)

print("_______________ON-FACE________________")
print("Sistema de Reconhecimento Facial Ativo")
print("======================================")
print("Comandos: [C] Cadastrar | [Q] Sair")
print("======================================")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Processamento para o reconhecimento
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locais = face_recognition.face_locations(rgb_frame)
    encodings = face_recognition.face_encodings(rgb_frame, locais)

    for (topo, direita, baixo, esquerda), enc in zip(locais, encodings):
        matches = face_recognition.compare_faces(rostos_conhecidos, enc)
        nome = "Desconhecido"
        if rostos_conhecidos:  # Só compara se há rostos conhecidos
            face_distances = face_recognition.face_distance(rostos_conhecidos, enc)
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                nome = nomes_conhecidos[best_match_index]

        # Desenha retângulo e nome
        cv2.rectangle(frame, (esquerda, topo), (direita, baixo), (0, 0, 255), 2)
        cv2.rectangle(frame, (esquerda, baixo - 35), (direita, baixo), (0, 0, 255), cv2.FILLED)
        cv2.putText(frame, nome, (esquerda + 6, baixo - 6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)

    cv2.imshow('Video', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c') and encodings:  # Só cadastra se há faces detectadas
        nome_novo = input("Digite o nome da pessoa: ")
        # Assume o primeiro encoding para cadastro
        rostos_conhecidos.append(encodings[0])
        nomes_conhecidos.append(nome_novo)
        save_faces()
        print(f"Rosto de {nome_novo} cadastrado.")

video_capture.release()
cv2.destroyAllWindows()