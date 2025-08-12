import cv2
import numpy as np


try:
    imagem = cv2.imread('masha.jpg')
    if imagem is None:
        raise FileNotFoundError("Arquivo de imagem não encontrado. Verifique o caminho.")
except FileNotFoundError as e:
    print(e)
    exit()

altura, largura, canais = imagem.shape
tipo_dados = imagem.dtype

print(f"Dimensões da imagem: Altura={altura}, Largura={largura}, Canais={canais}")
print(f"Tipo de dados da imagem: {tipo_dados}")


imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)


bordas = cv2.Canny(imagem_cinza, 100, 200)


contornos, _ = cv2.findContours(bordas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

imagem_com_contornos = imagem.copy()


if contornos:
    maior_contorno = max(contornos, key=cv2.contourArea)
    cv2.drawContours(imagem_com_contornos, [maior_contorno], -1, (0, 255, 0), 2)
    print("Contorno do maior elemento detectado e desenhado.")
else:
    print("Nenhum contorno detectado na imagem.")

cv2.imshow('Imagem Original', imagem)
cv2.imshow('Imagem em Escala de Cinza', imagem_cinza)
cv2.imshow('Bordas Detectadas (Canny)', bordas)
cv2.imshow('Elemento Rastreável', imagem_com_contornos)

cv2.waitKey(0)
cv2.destroyAllWindows()

# Desafio extra (opcional): Detecção de faces com Haar Cascade
# Para este passo, é necessário ter o arquivo 'haarcascade_frontalface_default.xml'.
# Você pode baixá-lo do repositório oficial do OpenCV no GitHub.
# Exemplo de código:
"""
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
if face_cascade.empty():
    print("Erro: Arquivo Haar Cascade não encontrado.")
else:
    rostos = face_cascade.detectMultiScale(imagem_cinza, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    for (x, y, w, h) in rostos:
        cv2.rectangle(imagem, (x, y), (x+w, y+h), (255, 0, 0), 2)
    
    cv2.imshow('Detecção de Rostos', imagem)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
"""