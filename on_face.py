r"""
================================================================================
 ON-FACE — Sistema de Reconhecimento Facial de Alta Performance
================================================================================
Autor: Claude (Anthropic) — desenvolvido como especialista em CG/Visão Computacional
Stack: OpenCV + InsightFace (ONNXRuntime) + NumPy

Por que InsightFace em vez de face_recognition/dlib?
  - face_recognition/dlib exigem compilação C++ via CMake no Windows, o que
    frequentemente quebra com Python 3.12 (falta de wheels pré-compiladas).
  - InsightFace usa modelos ONNX prontos (buffalo_l), instala via pip puro,
    roda em CPU (onnxruntime) ou GPU (onnxruntime-gpu) sem build local.
  - Gera embeddings faciais de 512 dimensões, com precisão de reconhecimento
    superior à abordagem HOG/CNN do dlib para a maioria dos casos de uso.

Instalação (Windows / Python 3.12):
    pip install insightface onnxruntime opencv-python numpy
    (para GPU NVIDIA, trocar por: pip install onnxruntime-gpu)

Uso:
    python on_face.py
    - Tecla 'C' -> cadastra o rosto em destaque (pede o nome no terminal)
    - Tecla 'Q' -> encerra o programa com segurança

================================================================================
 EMPACOTAMENTO COMO EXECUTÁVEL (.exe) — SEM DOWNLOAD EM TEMPO DE EXECUÇÃO
================================================================================
Este script busca o modelo em uma pasta LOCAL ("./models/buffalo_l"), ao lado
do script/executável, em vez de usar o cache padrão (~/.insightface). Isso
permite embutir o modelo dentro do .exe com o PyInstaller, então o cliente
final nunca precisa baixar nada — nem esperar.

Passo a passo (fazer UMA VEZ, na sua máquina de desenvolvimento):

  1. Baixe o modelo manualmente (só nesta etapa há download):
     https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip

  2. Extraia o .zip de forma que a estrutura fique assim, na mesma pasta
     do on_face.py:

        on_face.py
        models/
            buffalo_l/
                1k3d68.onnx
                2d106det.onnx
                det_10g.onnx
                genderage.onnx
                w600k_r50.onnx

  3. Instale o PyInstaller:
        pip install pyinstaller

  4. Gere o executável, embutindo a pasta "models" dentro do .exe:
        pyinstaller --onefile --name ON-FACE ^
            --add-data "models;models" ^
            on_face.py

     (no Windows o separador do --add-data é ";" — em Linux/Mac seria ":")

  5. O executável final fica em dist\ON-FACE.exe — já com o modelo embutido.
     Distribua esse único arquivo para o cliente: ele abre e funciona
     offline, sem baixar nada e sem esperar.

  Observação: o .exe fica maior (~300-400MB) porque carrega o modelo e o
  runtime do Python — isso é normal e é o preço de não depender de rede.
================================================================================
"""

import os
import sys
import cv2
import pickle
import numpy as np
from datetime import datetime

try:
    from insightface.app import FaceAnalysis
except ImportError:
    raise SystemExit(
        "\n[ON-FACE] Dependência ausente: 'insightface'.\n"
        "Instale com:  pip install insightface onnxruntime opencv-python numpy\n"
    )


def resource_base_path() -> str:
    """
    Retorna a pasta base de recursos, funcionando tanto em desenvolvimento
    (python on_face.py) quanto empacotado com PyInstaller (--onefile).
    O PyInstaller extrai os dados embutidos (--add-data) para uma pasta
    temporária apontada por sys._MEIPASS em tempo de execução.
    """
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS  # type: ignore[attr-defined]
    return os.path.dirname(os.path.abspath(__file__))


def resource_output_dir() -> str:
    """
    Pasta onde arquivos gerados em runtime (faces.pkl) devem ser salvos.
    Diferente de resource_base_path(): dados gravados pelo usuário NÃO podem
    ir para a pasta temporária do --onefile (ela é apagada ao fechar o app),
    então usamos a pasta real do executável/script.
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------
# Configurações globais
# ------------------------------------------------------------------------------
DB_PATH = os.path.join(resource_output_dir(), "faces.pkl")   # sempre ao lado do .exe/.py
MODELS_ROOT = resource_base_path()                            # pasta "models/" embutida/local
SIMILARITY_THRESHOLD = 0.45           # limiar de similaridade de cosseno (0-1)
WINDOW_TITLE = "ON-FACE - Reconhecimento Facial"

# Paleta visual (BGR)
COLOR_KNOWN = (80, 220, 120)          # verde suave — rosto reconhecido
COLOR_UNKNOWN = (60, 60, 230)         # vermelho suave — desconhecido
COLOR_TEXT_BG = (30, 30, 30)
COLOR_TEXT = (255, 255, 255)


class OnFaceSystem:
    """
    Classe principal do ON-FACE.

    Arquitetura pensada para expansão futura:
      - `vectorize_face()` isola a lógica de extração de embedding, podendo
        futuramente receber o vetor de um frame OU de uma imagem vinda de
        um upload web (painel HTML) sem alterar o restante do sistema.
      - `register_user()` recebe um ID_Usuario (hoje o nome; futuramente
        pode ser um UUID vindo de um banco SQL/NoSQL) e persiste o embedding
        vinculado a ele.
      - `database` é mantido em memória como dict {ID_Usuario: [embeddings]}
        e serializado em pickle — trocar `_load_database`/`_save_database`
        por chamadas a um banco (Postgres, MongoDB etc.) é o único ponto de
        integração necessário para escalar o projeto.
    """

    def __init__(self, db_path: str = DB_PATH, models_root: str = MODELS_ROOT,
                 det_size=(640, 640), ctx_id: int = 0):
        self.db_path = db_path
        self.database: dict[str, list[np.ndarray]] = {}

        print("[ON-FACE] Inicializando motor de reconhecimento facial (InsightFace)...")
        self._check_model_cache(models_root)

        # 'root' aponta para a pasta que contém "models/buffalo_l/*.onnx".
        # Se o modelo já existir ali (embutido no .exe ou copiado manualmente),
        # o InsightFace NÃO tenta baixar nada da internet.
        #
        # allowed_modules restringe aos módulos que o ON-FACE realmente usa:
        # detecção de rosto + extração do embedding de reconhecimento. Isso
        # evita carregar os módulos de landmarks 3D/2D e idade/gênero, que
        # não são usados aqui e cujo pipeline de alinhamento (estimate_affine_
        # matrix_3d23d) é uma fonte conhecida de crash em alguns ambientes
        # empacotados (PyInstaller) — o app abria e fechava sozinho por causa
        # disso.
        self.face_app = FaceAnalysis(name="buffalo_l", root=models_root,
                                      allowed_modules=["detection", "recognition"],
                                      providers=["CPUExecutionProvider"])
        # ctx_id = -1 força CPU; use ctx_id >= 0 com onnxruntime-gpu para usar GPU
        self.face_app.prepare(ctx_id=ctx_id if self._gpu_available() else -1, det_size=det_size)

        self._load_database()

    # --------------------------------------------------------------------
    # Infraestrutura / Utilitários
    # --------------------------------------------------------------------
    @staticmethod
    def _check_model_cache(models_root: str) -> None:
        """
        Verifica se o modelo 'buffalo_l' já está presente na pasta local
        (embutida no .exe ou copiada manualmente ao lado do script), ANTES
        de deixar o InsightFace decidir se baixa ou não.
        """
        model_dir = os.path.join(models_root, "models", "buffalo_l")
        # O ON-FACE só usa detecção (det_10g) e reconhecimento (w600k_r50).
        # Os outros 3 arquivos podem estar presentes ou não — não são exigidos.
        expected_files = {"det_10g.onnx", "w600k_r50.onnx"}

        if not os.path.isdir(model_dir):
            print(f"[ON-FACE] AVISO: modelo local não encontrado em '{model_dir}'.")
            print("           O InsightFace tentará baixar da internet (pode ser lento "
                  "ou falhar sem conexão). Veja as instruções de empacotamento no "
                  "cabeçalho deste arquivo para embutir o modelo e eliminar o download.")
            return

        found = {f for f in os.listdir(model_dir) if f.endswith(".onnx")}
        missing = expected_files - found
        zero_byte = [f for f in found if os.path.getsize(os.path.join(model_dir, f)) == 0]

        if missing or zero_byte:
            print(f"[ON-FACE] AVISO: modelo incompleto/corrompido em '{model_dir}'.")
            if missing:
                print(f"           Faltando: {sorted(missing)}")
            if zero_byte:
                print(f"           Arquivos com 0 bytes: {zero_byte}")
        else:
            print(f"[ON-FACE] Modelo 'buffalo_l' encontrado localmente "
                  f"({len(found)} arquivos .onnx). Nenhum download necessário.")

    @staticmethod
    def _gpu_available() -> bool:
        try:
            import onnxruntime as ort
            return "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            return False

    def _load_database(self) -> None:
        """Carrega os embeddings salvos. Não trava caso o arquivo não exista."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "rb") as f:
                    self.database = pickle.load(f)
                total = sum(len(v) for v in self.database.values())
                print(f"[ON-FACE] Base carregada: {len(self.database)} usuário(s), "
                      f"{total} amostra(s) de rosto.")
            except (EOFError, pickle.UnpicklingError, OSError):
                print("[ON-FACE] Aviso: arquivo de base corrompido ou vazio. Iniciando base nova.")
                self.database = {}
        else:
            print("[ON-FACE] Nenhuma base encontrada. Iniciando com base vazia.")
            self.database = {}

    def _save_database(self) -> None:
        with open(self.db_path, "wb") as f:
            pickle.dump(self.database, f)
        print(f"[ON-FACE] Base salva em '{self.db_path}'.")

    # --------------------------------------------------------------------
    # Núcleo de Visão Computacional
    # --------------------------------------------------------------------
    def detect_faces(self, frame: np.ndarray):
        """Executa detecção + extração de embeddings em um frame (BGR)."""
        return self.face_app.get(frame)

    def vectorize_face(self, face) -> np.ndarray:
        """
        Isola a lógica de vetorização facial.
        Recebe um objeto 'Face' do InsightFace (já contém .embedding, 512-D)
        e retorna o vetor normalizado, pronto para comparação ou persistência.

        Ponto de extensão futuro: esta função pode ser chamada a partir de
        uma rota HTTP do painel web (ex.: POST /api/faces/{ID_Usuario}),
        recebendo a imagem via upload em vez de um frame de webcam.
        """
        vec = face.embedding.astype(np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def match_face(self, embedding: np.ndarray):
        """Compara um embedding contra a base e retorna (ID_Usuario, score) ou (None, 0.0)."""
        best_id, best_score = None, 0.0
        for user_id, vectors in self.database.items():
            for stored_vec in vectors:
                score = self._cosine_similarity(embedding, stored_vec)
                if score > best_score:
                    best_score, best_id = score, user_id
        if best_score >= SIMILARITY_THRESHOLD:
            return best_id, best_score
        return None, best_score

    # --------------------------------------------------------------------
    # Cadastro de usuários (preparado para futura integração com banco)
    # --------------------------------------------------------------------
    def register_user(self, id_usuario: str, embedding: np.ndarray) -> None:
        """
        Persiste o embedding vinculado a um ID_Usuario.
        Hoje grava em faces.pkl; no futuro, troque o corpo deste método por
        um INSERT/UPSERT em banco SQL (ex.: tabela face_embeddings) ou em
        uma coleção NoSQL (ex.: MongoDB), mantendo a mesma assinatura.
        """
        self.database.setdefault(id_usuario, []).append(embedding)
        self._save_database()
        print(f"[ON-FACE] Usuário '{id_usuario}' cadastrado com sucesso "
              f"({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}).")

    @staticmethod
    def _focus_console_window() -> None:
        """
        Traz a janela do terminal (console) para frente automaticamente.
        Sem isso, ao apertar 'C' o programa espera input() no terminal, mas
        se a janela da câmera estiver em primeiro plano, o usuário não vê
        o pedido de nome e a janela da câmera parece 'travada'.
        Só funciona no Windows; em outros sistemas é ignorado silenciosamente.
        """
        if os.name != "nt":
            return
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            user32 = ctypes.windll.user32
            hwnd = kernel32.GetConsoleWindow()
            if hwnd:
                user32.ShowWindow(hwnd, 9)  # SW_RESTORE, caso esteja minimizada
                user32.SetForegroundWindow(hwnd)
        except Exception:
            pass  # Nunca deixar isso quebrar o cadastro por causa de foco de janela

    def handle_registration(self, frame: np.ndarray) -> None:
        """Fluxo disparado pela tecla 'C': detecta, escolhe o maior rosto e cadastra."""
        faces = self.detect_faces(frame)
        if not faces:
            print("[ON-FACE] Nenhum rosto detectado para cadastro. Tente novamente.")
            return

        # Seleciona o maior rosto em tela (mais próximo da câmera)
        target_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embedding = self.vectorize_face(target_face)

        print("\n" + "=" * 60)
        print("[ON-FACE] Rosto capturado! Veja a janela do TERMINAL para digitar o nome.")
        print("=" * 60)
        self._focus_console_window()

        nome = input("\n[ON-FACE] Digite o nome (ID_Usuario) para cadastro: ").strip()
        if not nome:
            print("[ON-FACE] Cadastro cancelado: nome vazio.")
            return

        self.register_user(nome, embedding)

    # --------------------------------------------------------------------
    # Overlay visual (moderno, com cantos arredondados)
    # --------------------------------------------------------------------
    @staticmethod
    def _draw_rounded_rect(img, pt1, pt2, color, thickness=2, radius=14):
        x1, y1 = pt1
        x2, y2 = pt2

        # Segmentos retos
        cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
        cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
        cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
        cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)

        # Cantos (arcos)
        cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)

    def _draw_label(self, img, text, x, y, color):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        pad = 6
        cv2.rectangle(img, (x, y - th - 2 * pad), (x + tw + 2 * pad, y), color, -1)
        cv2.putText(img, text, (x + pad, y - pad), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)

    def draw_overlay(self, frame: np.ndarray, face, user_id, score: float) -> None:
        x1, y1, x2, y2 = map(int, face.bbox)
        is_known = user_id is not None
        color = COLOR_KNOWN if is_known else COLOR_UNKNOWN
        label = f"{user_id} ({score*100:.0f}%)" if is_known else "Desconhecido"

        self._draw_rounded_rect(frame, (x1, y1), (x2, y2), color, thickness=2, radius=16)
        self._draw_label(frame, label, x1, y1 - 6, color)

    # --------------------------------------------------------------------
    # Loop principal de captura
    # --------------------------------------------------------------------
    @staticmethod
    def list_available_cameras(max_index: int = 6) -> list[int]:
        """
        Testa índices de câmera (0 a max_index-1) e retorna os que abrem com
        sucesso. Útil para localizar tanto a webcam física quanto câmeras
        virtuais como o Iriun Webcam, que aparecem como mais um índice.
        """
        found = []
        for i in range(max_index):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    found.append(i)
                cap.release()
        return found

    @classmethod
    def choose_camera_interactively(cls) -> int:
        """
        Lista as câmeras disponíveis (física + virtuais, ex.: Iriun Webcam)
        e deixa o usuário escolher qual usar nesta execução — sem precisar
        editar o código ou recompilar o .exe.
        """
        print("[ON-FACE] Procurando câmeras disponíveis...")
        cameras = cls.list_available_cameras()

        if not cameras:
            print("[ON-FACE] Nenhuma câmera encontrada. Usando índice 0 por padrão.")
            return 0

        if len(cameras) == 1:
            print(f"[ON-FACE] 1 câmera encontrada (índice {cameras[0]}). Usando ela.")
            return cameras[0]

        print(f"[ON-FACE] Câmeras encontradas: {cameras}")
        print("          Dica: se o Iriun Webcam estiver aberto no celular e conectado,")
        print("          ele aparece como um índice a mais na lista (geralmente 1 ou 2).")
        escolha = input(f"[ON-FACE] Digite o número da câmera a usar {cameras} "
                         f"(Enter = {cameras[0]}): ").strip()

        if not escolha:
            return cameras[0]
        try:
            idx = int(escolha)
            if idx in cameras:
                return idx
            print(f"[ON-FACE] Índice {idx} não está na lista testada, tentando mesmo assim.")
            return idx
        except ValueError:
            print(f"[ON-FACE] Entrada inválida, usando câmera {cameras[0]}.")
            return cameras[0]

    def run(self, camera_index: int = 0) -> None:
        print("[ON-FACE] Abrindo webcam...")
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)  # CAP_DSHOW = estabilidade no Windows

        if not cap.isOpened():
            print("[ON-FACE] ERRO: não foi possível acessar a webcam.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("[ON-FACE] Sistema em execução. [C] Cadastrar  |  [Q] Sair")

        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ON-FACE] Falha ao ler frame da câmera.")
                break

            frame = cv2.flip(frame, 1)  # efeito espelho, mais natural para o usuário
            faces = self.detect_faces(frame)

            for face in faces:
                embedding = self.vectorize_face(face)
                user_id, score = self.match_face(embedding)
                self.draw_overlay(frame, face, user_id, score)

            self._draw_status_bar(frame, len(faces))

            cv2.imshow(WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("[ON-FACE] Encerrando...")
                break
            elif key == ord("c"):
                # Mostra um aviso na própria janela ANTES de travar esperando
                # input() no terminal, para o usuário nunca achar que travou.
                notice_frame = frame.copy()
                h, w = notice_frame.shape[:2]
                cv2.rectangle(notice_frame, (0, h // 2 - 40), (w, h // 2 + 40), (0, 0, 0), -1)
                cv2.putText(notice_frame, "Veja o TERMINAL para digitar o nome...",
                            (20, h // 2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW_TITLE, notice_frame)
                cv2.waitKey(1)  # força o redraw antes de travar em input()

                self.handle_registration(frame)

        cap.release()
        cv2.destroyAllWindows()

    @staticmethod
    def _draw_status_bar(frame, num_faces: int) -> None:
        h, w = frame.shape[:2]
        text = f"ON-FACE  |  Rostos detectados: {num_faces}  |  [C] Cadastrar  [Q] Sair"
        cv2.rectangle(frame, (0, h - 34), (w, h), COLOR_TEXT_BG, -1)
        cv2.putText(frame, text, (12, h - 11), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, COLOR_TEXT, 1, cv2.LINE_AA)


# ----------------------------------------------------------------------------
# Ponto de entrada
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    sistema = OnFaceSystem(db_path=DB_PATH)
    camera_escolhida = sistema.choose_camera_interactively()
    sistema.run(camera_index=camera_escolhida)
