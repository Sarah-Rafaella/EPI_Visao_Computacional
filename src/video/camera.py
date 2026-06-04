import cv2
import yt_dlp

class VideoCapture:
    def __init__(self, source=0):
        self.cap = cv2.VideoCapture(source)
        if isinstance(source, str) and "youtube.com" in source:
            ydl_opts = {"format": "best"}
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(source, download=False)
                video_url = info["url"]
            self.cap = cv2.VideoCapture(video_url)
        else:
            self.cap = cv2.VideoCapture(source)
            
        if not self.cap.isOpened():
            print("Erro: Não foi possível abrir a fonte de vídeo.")       

    def get_frame(self):
        ret, frame = self.cap.read()
        return frame if ret else None

    def display_frame(self, frame, window_name="Detecção de EPI Individual"):
        # Reativado para o usuário ver a janela do vídeo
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
        x1, y1, x2, y2 = map(int, bbox)
        color = (0, 255, 0) if status else (0, 0, 255)
        
        # ALTERAÇÃO: O ponto de foco só aparece quando o capacete é detectado (status=True)
        if status:
            # Calcula o centro para o ponto de marcação
            center_x = x1 + (x2 - x1) // 2
            center_y = y1 + (y2 - y1) // 2
            
            # Desenha APENAS um ponto de foco bem pequeno (círculo preenchido)
            # Isso economiza dados, pois altera o mínimo de pixels possível na tela
            cv2.circle(frame, (center_x, center_y), 5, (255, 255, 255), -1) # Fundo branco pequeno
            cv2.circle(frame, (center_x, center_y), 3, color, -1)           # Ponto colorido de foco
            
            # Retorna aqui para não desenhar retângulos ou textos quando estiver OK
            return frame

        # --- ABAIXO SÓ EXECUTA SE FOR INFRAÇÃO (SEM EPI) ---
        
        # Desenha a caixa de fundo da mensagem de alerta
        msg_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(frame, (x1, y1 - 35), (x1 + msg_size[0] + 10, y1 - 5), color, -1)
        
        # Desenha o texto da mensagem "SEM EPI"
        cv2.putText(frame, message, (x1 + 5, y1 - 12), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Desenha a caixa delimitadora vermelha na pessoa para chamar a atenção
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        return frame

    def release(self):
        self.cap.release()
        # Reativado para fechar as janelas corretamente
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