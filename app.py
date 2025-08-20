from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
from datetime import datetime, timedelta
import random
import os

app = Flask(__name__)
CORS(app)

prediction_cache = {}

# 簡化版特徵提取
def extract_features(history):
    if len(history) < 3:
        return [0.33, 0.33, 0.34, 0.5, 0.5]
    
    last_5 = history[-5:] if len(history) >= 5 else history
    last_10 = history[-10:] if len(history) >= 10 else history
    
    features = []
    
    # 基礎概率特徵
    for period in [last_5, last_10]:
        b_prob = period.count('B') / len(period)
        p_prob = period.count('P') / len(period)
        t_prob = period.count('T') / len(period) if 'T' in period else 0.0
        features.extend([b_prob, p_prob, t_prob])
    
    # 簡單趨勢特徵
    features.extend([
        detect_alternating_pattern(history),
        detect_streak_pattern(history)
    ])
    
    return features

def detect_alternating_pattern(history):
    if len(history) < 4:
        return 0.5
    
    alternations = 0
    for i in range(1, min(8, len(history))):
        if (history[-i] in ['B','P'] and 
            history[-(i+1)] in ['B','P'] and 
            history[-i] != history[-(i+1)]):
            alternations += 1
    
    return alternations / min(7, len(history)-1)

def detect_streak_pattern(history):
    if len(history) < 3:
        return 0.5
    
    current_streak = 1
    current_side = history[-1]
    
    for i in range(2, min(6, len(history)+1)):
        if history[-i] == current_side:
            current_streak += 1
        else:
            break
    
    return current_streak / 5.0

def detect_stuck_pattern(history, min_history=8):
    if len(history) < min_history:
        return False, None
    
    recent = history[-min_history:]
    
    if all(x == 'B' for x in recent):
        return True, 'B'
    if all(x == 'P' for x in recent):
        return True, 'P'
    
    b_count = recent.count('B')
    p_count = recent.count('P')
    
    if b_count >= 6:
        return True, 'B'
    if p_count >= 6:
        return True, 'P'
    
    return False, None

def avoid_stuck_prediction(raw_prediction, history):
    if len(history) < 8:
        return raw_prediction
    
    is_stuck, stuck_side = detect_stuck_pattern(history)
    
    if not is_stuck:
        return raw_prediction
    
    prob_b = raw_prediction['probB']
    prob_p = raw_prediction['probP']
    prob_t = raw_prediction['probT']
    
    if stuck_side == 'B' and prob_b > 0.6:
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = max(0.4, prob_b - adjustment)
        new_prob_p = min(0.55, prob_p + adjustment * 0.8)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
        
    elif stuck_side == 'P' and prob_p > 0.6:
        adjustment = random.uniform(0.1, 0.2)
        new_prob_b = min(0.55, prob_b + adjustment * 0.8)
        new_prob_p = max(0.4, prob_p - adjustment)
        new_prob_t = max(0.05, prob_t - adjustment * 0.2)
    
    else:
        return raw_prediction
    
    total = new_prob_b + new_prob_p + new_prob_t
    return {
        'probB': new_prob_b / total,
        'probP': new_prob_p / total,
        'probT': new_prob_t / total
    }

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        history = data.get('history', [])
        
        if len(history) < 3:
            return jsonify({'probB': 0.45, 'probP': 0.45, 'probT': 0.1})
        
        # 基於歷史的簡單預測
        b_count = history.count('B')
        p_count = history.count('P')
        t_count = history.count('T')
        total = len(history)
        
        # 基礎概率加上隨機調整
        prob_b = b_count/total + random.uniform(-0.1, 0.1)
        prob_p = p_count/total + random.uniform(-0.1, 0.1)
        prob_t = t_count/total + random.uniform(-0.05, 0.05)
        
        # 正規化
        total_prob = prob_b + prob_p + prob_t
        result = {
            'probB': max(0.1, min(0.8, prob_b/total_prob)),
            'probP': max(0.1, min(0.8, prob_p/total_prob)),
            'probT': max(0.01, min(0.2, prob_t/total_prob))
        }
        
        # 防鬼打牆處理
        result = avoid_stuck_prediction(result, history)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e), 'probB': 0.45, 'probP': 0.45, 'probT': 0.1})

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0',
        'anti_stuck': 'enabled'
    })

@app.route('/')
def home():
    return jsonify({
        'message': 'Baccarat AI Prediction API',
        'status': 'operational',
        'endpoints': ['/predict', '/health']
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)