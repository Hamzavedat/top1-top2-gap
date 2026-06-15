import re
import json
import numpy as np
import pandas as pd

def extract_features_from_row(row):
    """
    Bu fonksiyon SADECE top1-top2 olasılık farkı grafiğinden/değerlerinden özellikleri çıkarır.
    İndirgenmiş, temiz ve yüksek bilgi değerli özellik seti kullanır.
    """
    text = row.get('first_answer', '')
    final_ans = str(row.get('first_predicted_number', ''))
    logprobs_str = row.get('first_logprobs_json', '')
    
    if pd.isna(logprobs_str) or not isinstance(logprobs_str, str) or logprobs_str.strip() == '':
        return None
    
    try:
        logprobs = json.loads(logprobs_str)
    except Exception:
        return None
        
    gaps = [token['gap'] for token in logprobs]
    if not gaps:
        return None
        
    
    # 1. Base statistics
    mean_gap = np.mean(gaps)
    std_gap = np.std(gaps)
    
    # Ratios
    ratio_5 = np.mean([1 if g < 5.0 else 0 for g in gaps])
    ratio_10 = np.mean([1 if g < 10.0 else 0 for g in gaps])
    ratio_20 = np.mean([1 if g < 20.0 else 0 for g in gaps])
    ratio_50 = np.mean([1 if g < 50.0 else 0 for g in gaps])
    
    # 2. Final Answer Gap
    final_gap = None
    if final_ans and isinstance(text, str):
        final_ans_clean = re.sub(r'[.,\s]', '', final_ans)
        match_gaps = []
        accumulated_text = ""
        for token in reversed(logprobs):
            t = token['t']
            t_clean = re.sub(r'[.,\s]', '', t)
            if t_clean:
                accumulated_text = t_clean + accumulated_text
                match_gaps.append(token['gap'])
                if final_ans_clean in accumulated_text:
                    break
        if match_gaps:
            final_gap = np.mean(match_gaps)
            
    if final_gap is None:
        final_gap = np.mean(gaps[-3:]) if len(gaps) >= 3 else mean_gap
        
    last_gap = gaps[-1]
    last3_gap = np.mean(gaps[-3:]) if len(gaps) >= 3 else np.mean(gaps)
        
    # 3. Jump Count (Sadece pozitif/yukarı sıçramalar)
    jump_count = sum(1 for i in range(1, len(gaps)) if (gaps[i] - gaps[i-1]) > 20)
    
    # 4. Drop Count (Top performing drop surprise feature)
    drop_count = sum(1 for i in range(1, len(gaps)) if (gaps[i] - gaps[i-1]) < -20)

    # 5. Crossings (State crossings)
    crossings_20 = 0
    for i in range(1, len(gaps)):
        if (gaps[i-1] < 20.0 and gaps[i] >= 20.0) or (gaps[i-1] >= 20.0 and gaps[i] < 20.0):
            crossings_20 += 1
            
    # 6. Extrema
    local_valleys = 0
    deep_valleys = 0
    for i in range(1, len(gaps) - 1):
        if gaps[i] < gaps[i-1] and gaps[i] < gaps[i+1]:
            local_valleys += 1
            if gaps[i] < 20.0:
                deep_valleys += 1
                
    # 7. Dispersion
    gap_coef_variation = std_gap / (mean_gap + 1e-5)
    
    # 8. New Confidence Dynamics Features
    tail_size = max(1, int(len(gaps) * 0.2))
    tail_mean_gap = np.mean(gaps[-tail_size:])
    
    head_size = max(1, int(len(gaps) * 0.2))
    head_gap = np.mean(gaps[:head_size])
    confidence_trend = tail_mean_gap - head_gap
    
    max_low_streak = 0
    current_streak = 0
    for g in gaps:
        if g < 20.0:
            current_streak += 1
            max_low_streak = max(max_low_streak, current_streak)
        else:
            current_streak = 0
            
    gap_slope = np.polyfit(np.arange(len(gaps)), gaps, 1)[0] if len(gaps) > 1 else 0.0
    
    neg_drops = [gaps[i]-gaps[i-1] for i in range(1, len(gaps)) if gaps[i]-gaps[i-1] < 0]
    mean_neg_drop = abs(np.mean(neg_drops)) if neg_drops else 0.0
    
    burst_segments = 0
    in_burst = False
    for g in gaps:
        if g < 20.0:
            if not in_burst:
                burst_segments += 1
                in_burst = True
        else:
            in_burst = False

    features = {
        "mean_gap": mean_gap,
        "std_gap": std_gap,
        "ratio_5": ratio_5,
        "ratio_10": ratio_10,
        "ratio_20": ratio_20,
        "ratio_50": ratio_50,
        "final_gap": final_gap,
        "last_gap": last_gap,
        "last3_gap": last3_gap,
        
        "jump_count": jump_count,
        "burst_segments": burst_segments,
        "drop_count": drop_count,
        "crossings_20": crossings_20,
        "deep_valleys": deep_valleys,
        "gap_coef_variation": gap_coef_variation,
        
        "tail_mean_gap": tail_mean_gap,
        "confidence_trend": confidence_trend,
        "max_low_streak": max_low_streak,
        "gap_slope": gap_slope,
        "mean_neg_drop": mean_neg_drop
    }
    
    return features

def extract_features(df):
    """
    Verilen ham veri çerçevesindeki (dataframe) tüm satırlar için özellikleri çıkarır.
    """
    print("⚙️ Özellik çıkarımı yapılıyor...")
    features_list = []
    total = len(df)
    
    for idx, row in df.iterrows():
        feat = extract_features_from_row(row)
        if feat is not None:
            feat['dataset_index'] = row.get('dataset_index')
            if 'first_answer_correct' in row:
                feat['first_answer_correct'] = row['first_answer_correct']
            if 'transition_class' in row:
                feat['transition_class'] = row['transition_class']
            if 'answer_changed' in row:
                feat['answer_changed'] = row['answer_changed']
            features_list.append(feat)
            
        if (idx + 1) % 500 == 0 or idx + 1 == total:
            print(f" - {idx + 1}/{total} satır işlendi...")
            
    return pd.DataFrame(features_list)
