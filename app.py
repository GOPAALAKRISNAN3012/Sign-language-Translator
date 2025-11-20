
#--------ithu than crct code===
from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
from realtime_utils import ASLTranslator
from chatbot import ChatBot

app = Flask(__name__)
translator = ASLTranslator()
chatbot = ChatBot()

@app.route('/')
def welcome():
    return render_template('welcome.html')

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

def gen():
    while True:
        frame = translator.get_processed_frame()
        ret, jpeg = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n\r\n')

@app.route('/add_letter', methods=['GET'])
def add_letter():
    predicted_letter = translator.get_predicted_letter()
    return jsonify({'letter': predicted_letter or ''})

@app.route('/clear_word', methods=['POST'])
def clear_word():
    translator.letter_buffer.clear()
    return jsonify({'message': 'Word cleared'})

@app.route('/get_suggestion', methods=['GET'])
def get_suggestion():
    word = request.args.get('word', '')
    page = int(request.args.get('page', 0))
    suggestions = chatbot.get_suggestion(word, page)
    return jsonify({'suggestions': suggestions, 'next_page': page + 1})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
# --------ithu than crct code===