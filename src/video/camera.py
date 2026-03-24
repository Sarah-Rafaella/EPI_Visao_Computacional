import cv2
import yt_dlp

class VideoCapture:
    def __init__(self, source=0):
        self.cap = cv2.VideoCapture(source)

        if isinstance(source, str) and "youtube.com" in source:
            print("Obtendo stream do YouTube...")

            ydl_opts = {'format': 'best'}
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(source, download=False)
                video_url = info['url']
                
            self.cap = cv2.VideoCapture(video_url)
        else:
            # Webcam ou arquivo local
            self.cap = cv2.VideoCapture(source)
            
        if not self.cap.isOpened():
            print("Erro: Não foi possível abrir a fonte de vídeo.")       

    def get_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def display_frame(self, frame, window_name="Detecção de EPI Individual"):
        cv2.imshow(window_name, frame)

    def draw_bbox(self, frame, bbox, label, color=(0, 255, 0)):
        """
        Desenha uma caixa delimitadora no frame.
        """
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame

    def draw_alert_individual(self, frame, bbox, message, status):
        """
        Desenha um alerta individual acima da cabeça de cada pessoa.
        :param status: True para OK, False para SEM EPI.
        """
        x1, y1, x2, y2 = map(int, bbox)
        color = (0, 255, 0) if status else (0, 0, 255) # Verde se OK, Vermelho se SEM EPI
        
        # Desenha a caixa de fundo da mensagem
        msg_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(frame, (x1, y1 - 35), (x1 + msg_size[0] + 10, y1 - 5), color, -1)
        
        # Desenha o texto da mensagem
        cv2.putText(frame, message, (x1 + 5, y1 - 12), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Desenha a caixa delimitadora colorida na pessoa
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        return frame

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    # Teste simples da webcam
    video = VideoCapture(0)
    print("Pressione 'q' para sair do teste de vídeo.")
    
    while True:
        frame = video.get_frame()
        if frame is None:
            break
        video.display_frame(frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    video.release()
