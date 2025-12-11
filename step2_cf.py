"""
Step 2: Content-Based 모델 구축 (수정버전)
- Feature Engineering (10개 features)
- Target Variable 생성 (GOOD/MEDIUM/BAD)
- Train/Val/Test Split (시계열)
- Naive Bayes 분류기 구현
- 평가 지표 계산

데이터 구조:
Product ID, Product Name, Grade, Card_ID, Date, YearMonth, Price
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# =============================================================================
# 2.1 데이터 로드
# =============================================================================

def load_cleaned_data(filepath='charizard_prices_cleaned.csv'):
    """
    Step 1에서 정제된 데이터 로드
    """
    print("="*80)
    print("2.1 데이터 로드")
    print("="*80)
    
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # YearMonth가 문자열로 저장되어 있을 수 있음
    if df['YearMonth'].dtype == 'object':
        df['YearMonth'] = pd.to_datetime(df['YearMonth'])
    
    print(f"\n✅ 데이터 로드 완료: {filepath}")
    print(f"   - Shape: {df.shape}")
    print(f"   - Columns: {df.columns.tolist()}")
    print(f"   - 기간: {df['Date'].min()} ~ {df['Date'].max()}")
    print(f"   - 고유 카드: {df['Card_ID'].nunique()}")
    print(f"   - Grade 종류: {df['Grade'].unique()}")
    
    return df


# =============================================================================
# 2.2 Feature Engineering (10개 features)
# =============================================================================

def create_features(df):
    """
    10개 Feature 생성:
    1. growth_3m, growth_6m, growth_12m (성장률)
    2. volatility, max_drawdown (리스크)
    3. momentum, acceleration (모멘텀)
    4. grade_premium (등급 프리미엄)
    5. relative_price (상대 가격)
    6. market_trend (시장 추세)
    """
    print("\n" + "="*80)
    print("2.2 Feature Engineering")
    print("="*80)
    
    df_features = df.copy()
    df_features = df_features.sort_values(['Card_ID', 'Date']).reset_index(drop=True)
    
    print("\n🔧 Feature 생성 중...")
    print(f"   - 총 카드 수: {df_features['Card_ID'].nunique()}")
    
    # 각 카드별로 feature 계산
    feature_list = []
    
    for idx, card_id in enumerate(df_features['Card_ID'].unique()):
        if (idx + 1) % 100 == 0:
            print(f"   - 진행: {idx + 1}/{df_features['Card_ID'].nunique()}")
        
        card_data = df_features[df_features['Card_ID'] == card_id].copy()
        card_data = card_data.sort_values('Date').reset_index(drop=True)
        
        # Feature 계산을 위한 임시 컬럼들
        card_data['price_3m_ago'] = card_data['Price'].shift(3)
        card_data['price_6m_ago'] = card_data['Price'].shift(6)
        card_data['price_12m_ago'] = card_data['Price'].shift(12)
        
        # 1. 성장률 지표
        card_data['growth_3m'] = (card_data['Price'] - card_data['price_3m_ago']) / card_data['price_3m_ago']
        card_data['growth_6m'] = (card_data['Price'] - card_data['price_6m_ago']) / card_data['price_6m_ago']
        card_data['growth_12m'] = (card_data['Price'] - card_data['price_12m_ago']) / card_data['price_12m_ago']
        
        # 무한대 값 처리
        card_data['growth_3m'] = card_data['growth_3m'].replace([np.inf, -np.inf], np.nan)
        card_data['growth_6m'] = card_data['growth_6m'].replace([np.inf, -np.inf], np.nan)
        card_data['growth_12m'] = card_data['growth_12m'].replace([np.inf, -np.inf], np.nan)
        
        # 2. 리스크 지표 - Volatility (최근 6개월)
        rolling_std = card_data['Price'].rolling(window=6, min_periods=3).std()
        rolling_mean = card_data['Price'].rolling(window=6, min_periods=3).mean()
        card_data['volatility'] = rolling_std / rolling_mean
        card_data['volatility'] = card_data['volatility'].replace([np.inf, -np.inf], np.nan)
        
        # 2. 리스크 지표 - Max Drawdown (최근 12개월)
        card_data['rolling_max'] = card_data['Price'].rolling(window=12, min_periods=6).max()
        card_data['max_drawdown'] = (card_data['rolling_max'] - card_data['Price']) / card_data['rolling_max']
        card_data['max_drawdown'] = card_data['max_drawdown'].replace([np.inf, -np.inf], np.nan)
        
        # 3. 모멘텀 지표
        # Momentum = 최근 3개월 평균 성장률 - 이전 3개월 평균 성장률
        card_data['growth_lag3'] = card_data['growth_3m'].shift(3)
        card_data['momentum'] = card_data['growth_3m'] - card_data['growth_lag3']
        card_data['momentum'] = card_data['momentum'].replace([np.inf, -np.inf], np.nan)
        
        # Acceleration = growth_3m - growth_6m
        card_data['acceleration'] = card_data['growth_3m'] - card_data['growth_6m']
        card_data['acceleration'] = card_data['acceleration'].replace([np.inf, -np.inf], np.nan)
        
        feature_list.append(card_data)
    
    df_with_features = pd.concat(feature_list, ignore_index=True)
    print(f"   ✅ 카드별 Feature 계산 완료")
    
    # 4. 등급 프리미엄 (Grade 10 vs Grade 9.5)
    print("\n🔧 등급 프리미엄 계산 중...")
    grade_premium = calculate_grade_premium(df_with_features)
    df_with_features = df_with_features.merge(grade_premium, on=['Product Name', 'Date'], how='left')
    
    # 5. 상대 가격 (같은 Product Name 내에서 Grade별)
    print("\n🔧 상대 가격 계산 중...")
    df_with_features['relative_price'] = df_with_features.groupby(['Product Name', 'Date'])['Price'].transform(
        lambda x: x / x.mean() if len(x) > 1 else 1.0
    )
    
    # 6. 시장 추세 (전체 카드의 평균 3개월 성장률)
    print("\n🔧 시장 추세 계산 중...")
    market_trend = df_with_features.groupby('Date')['growth_3m'].mean().reset_index()
    market_trend.columns = ['Date', 'market_trend']
    df_with_features = df_with_features.merge(market_trend, on='Date', how='left')
    
    # Feature 컬럼 정리
    feature_cols = [
        'growth_3m', 'growth_6m', 'growth_12m',
        'volatility', 'max_drawdown',
        'momentum', 'acceleration',
        'grade_premium',
        'relative_price',
        'market_trend'
    ]
    
    print(f"\n✅ Feature 생성 완료:")
    print(f"   - 총 Feature 수: {len(feature_cols)}")
    print(f"   - Feature 목록:")
    for i, col in enumerate(feature_cols, 1):
        print(f"      {i}. {col}")
    
    # 결측치 확인
    print(f"\n📊 Feature 결측치 비율:")
    for col in feature_cols:
        null_count = df_with_features[col].isnull().sum()
        null_pct = null_count / len(df_with_features) * 100
        print(f"   - {col:20s}: {null_count:6,} ({null_pct:5.2f}%)")
    
    return df_with_features, feature_cols


def calculate_grade_premium(df):
    """
    등급 프리미엄 계산: Grade 10 / Grade 9.5
    같은 Product Name, 같은 Date에서 계산
    """
    grade_pivot = df.pivot_table(
        index=['Product Name', 'Date'],
        columns='Grade',
        values='Price',
        aggfunc='mean'
    ).reset_index()
    
    # Grade 10과 Grade 9.5가 모두 있는 경우만 계산
    if 'Grade 10' in grade_pivot.columns and 'Grade 9.5' in grade_pivot.columns:
        grade_pivot['grade_premium'] = grade_pivot['Grade 10'] / grade_pivot['Grade 9.5']
        # 무한대 값 처리
        grade_pivot['grade_premium'] = grade_pivot['grade_premium'].replace([np.inf, -np.inf], np.nan)
    else:
        grade_pivot['grade_premium'] = 1.0
    
    # Grade 10과 Grade 9.5가 없는 경우 1.0으로 채움
    grade_pivot['grade_premium'] = grade_pivot['grade_premium'].fillna(1.0)
    
    return grade_pivot[['Product Name', 'Date', 'grade_premium']]


# =============================================================================
# 2.3 Target Variable 생성
# =============================================================================

def create_target_variable(df, feature_cols):
    """
    Target Variable 생성:
    - 3개월 후 수익률 계산
    - GOOD (≥15%), MEDIUM (5-15%), BAD (<5%)
    """
    print("\n" + "="*80)
    print("2.3 Target Variable 생성")
    print("="*80)
    
    df_target = df.copy()
    df_target = df_target.sort_values(['Card_ID', 'Date']).reset_index(drop=True)
    
    print("\n🔧 3개월 후 가격 및 수익률 계산 중...")
    
    # 각 카드별로 3개월 후 가격 계산
    df_target['price_3m_future'] = df_target.groupby('Card_ID')['Price'].shift(-3)
    df_target['return_3m'] = (df_target['price_3m_future'] - df_target['Price']) / df_target['Price']
    
    # 무한대 값 처리
    df_target['return_3m'] = df_target['return_3m'].replace([np.inf, -np.inf], np.nan)
    
    # Target Label 생성
    def classify_return(ret):
        if pd.isna(ret):
            return np.nan
        elif ret >= 0.15:
            return 'GOOD'
        elif ret >= 0.05:
            return 'MEDIUM'
        else:
            return 'BAD'
    
    df_target['target_label'] = df_target['return_3m'].apply(classify_return)
    
    # 숫자 인코딩
    label_mapping = {'BAD': 0, 'MEDIUM': 1, 'GOOD': 2}
    df_target['target'] = df_target['target_label'].map(label_mapping)
    
    # 유효한 데이터만 선택 (Feature와 Target 모두 있는 경우)
    valid_mask = df_target[feature_cols + ['target']].notna().all(axis=1)
    df_valid = df_target[valid_mask].copy()
    
    print(f"\n📊 Target Variable 통계:")
    print(f"   - 전체 레코드: {len(df_target):,}")
    print(f"   - 유효 레코드 (Feature + Target): {len(df_valid):,}")
    print(f"   - 제거됨: {len(df_target) - len(df_valid):,} ({(len(df_target) - len(df_valid))/len(df_target)*100:.2f}%)")
    
    if len(df_valid) == 0:
        print("\n❌ 경고: 유효한 데이터가 없습니다!")
        return df_valid
    
    print(f"\n📊 Target Label 분포:")
    target_dist = df_valid['target_label'].value_counts().sort_index()
    print(target_dist)
    
    print(f"\n📊 Target Label 비율:")
    target_dist_pct = df_valid['target_label'].value_counts(normalize=True).sort_index() * 100
    for label, pct in target_dist_pct.items():
        print(f"   - {label:10s}: {pct:6.2f}%")
    
    print(f"\n📊 3개월 수익률 통계:")
    return_stats = df_valid['return_3m'].describe()
    print(return_stats)
    
    return df_valid


# =============================================================================
# 2.4 Train/Val/Test Split (시계열)
# =============================================================================

def split_data(df, feature_cols):
    """
    시계열 데이터 분할:
    실제 기간에 맞춰 조정:
    - Train: 2021-02 ~ 2023-11 (약 70%)
    - Validation: 2023-12 ~ 2024-11 (약 20%)
    - Test: 2024-12 ~ 2025-08 (약 10%)
    """
    print("\n" + "="*80)
    print("2.4 Train/Val/Test Split")
    print("="*80)
    
    print(f"\n📊 전체 데이터 기간:")
    print(f"   - 시작: {df['Date'].min()}")
    print(f"   - 종료: {df['Date'].max()}")
    print(f"   - 총 레코드: {len(df):,}")
    
    # 날짜 기준 분할
    train_end = pd.Timestamp('2023-11-30')
    val_end = pd.Timestamp('2024-11-30')
    
    train_df = df[df['Date'] <= train_end].copy()
    val_df = df[(df['Date'] > train_end) & (df['Date'] <= val_end)].copy()
    test_df = df[df['Date'] > val_end].copy()
    
    print(f"\n📊 데이터 분할 결과:")
    if len(train_df) > 0:
        print(f"   Train: {train_df['Date'].min()} ~ {train_df['Date'].max()} ({len(train_df):,} rows)")
    else:
        print(f"   Train: 데이터 없음")
    
    if len(val_df) > 0:
        print(f"   Val:   {val_df['Date'].min()} ~ {val_df['Date'].max()} ({len(val_df):,} rows)")
    else:
        print(f"   Val:   데이터 없음")
    
    if len(test_df) > 0:
        print(f"   Test:  {test_df['Date'].min()} ~ {test_df['Date'].max()} ({len(test_df):,} rows)")
    else:
        print(f"   Test:  데이터 없음")
    
    print(f"\n📊 분할 비율:")
    total = len(train_df) + len(val_df) + len(test_df)
    if total > 0:
        print(f"   Train: {len(train_df)/total*100:.1f}%")
        print(f"   Val:   {len(val_df)/total*100:.1f}%")
        print(f"   Test:  {len(test_df)/total*100:.1f}%")
    
    # Target 분포 확인
    if len(train_df) > 0:
        print(f"\n📊 Train Set Target 분포:")
        train_dist = train_df['target_label'].value_counts(normalize=True).sort_index() * 100
        for label, pct in train_dist.items():
            print(f"   - {label:10s}: {pct:6.2f}%")
    
    if len(val_df) > 0:
        print(f"\n📊 Val Set Target 분포:")
        val_dist = val_df['target_label'].value_counts(normalize=True).sort_index() * 100
        for label, pct in val_dist.items():
            print(f"   - {label:10s}: {pct:6.2f}%")
    
    if len(test_df) > 0:
        print(f"\n📊 Test Set Target 분포:")
        test_dist = test_df['target_label'].value_counts(normalize=True).sort_index() * 100
        for label, pct in test_dist.items():
            print(f"   - {label:10s}: {pct:6.2f}%")
    
    # X, y 분리
    X_train = train_df[feature_cols].values
    y_train = train_df['target'].values
    
    X_val = val_df[feature_cols].values
    y_val = val_df['target'].values
    
    X_test = test_df[feature_cols].values
    y_test = test_df['target'].values
    
    return (X_train, y_train, train_df), (X_val, y_val, val_df), (X_test, y_test, test_df)


# =============================================================================
# 2.5 Naive Bayes 모델 학습
# =============================================================================

def train_naive_bayes(X_train, y_train, X_val, y_val):
    """
    Gaussian Naive Bayes 모델 학습
    """
    print("\n" + "="*80)
    print("2.5 Naive Bayes 모델 학습")
    print("="*80)
    
    if len(X_train) == 0:
        print("\n❌ 경고: Train 데이터가 없습니다!")
        return None, None
    
    # Feature Scaling
    print("\n🔧 Feature Scaling 중...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val) if len(X_val) > 0 else None
    
    # 모델 학습
    print("\n🔧 Gaussian Naive Bayes 학습 중...")
    model = GaussianNB()
    model.fit(X_train_scaled, y_train)
    
    # 학습 결과
    train_score = model.score(X_train_scaled, y_train)
    print(f"\n✅ 모델 학습 완료:")
    print(f"   - Train Accuracy: {train_score:.4f}")
    
    if X_val_scaled is not None and len(X_val) > 0:
        val_score = model.score(X_val_scaled, y_val)
        print(f"   - Val Accuracy: {val_score:.4f}")
    
    return model, scaler


# =============================================================================
# 2.6 모델 평가
# =============================================================================
# =============================================================================
# 2.6 모델 평가 (확장 버전 - ROC/F1 추가)
# =============================================================================

from sklearn.metrics import (
    roc_auc_score, 
    roc_curve,
    precision_recall_curve,
    auc
)

def evaluate_model_extended(model, scaler, X_test, y_test, test_df, feature_cols):
    """
    모델 평가 (ROC, F1 확장 버전)
    """
    print("\n" + "="*80)
    print("2.6 모델 평가 (Extended)")
    print("="*80)
    
    if model is None or scaler is None:
        print("\n❌ 모델이 학습되지 않았습니다!")
        return None, None, None
    
    if len(X_test) == 0:
        print("\n❌ Test 데이터가 없습니다!")
        return None, None, None
    
    # Prediction
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    
    # 예측값 검증
    print(f"\n🔍 예측값 검증:")
    print(f"   - y_pred dtype: {y_pred.dtype}")
    print(f"   - y_pred range: {y_pred.min()} ~ {y_pred.max()}")
    print(f"   - y_pred shape: {y_pred.shape}")
    print(f"   - y_pred_proba shape: {y_pred_proba.shape}")
    
    if not np.all(np.isin(y_pred, [0, 1, 2])):
        print(f"   ⚠️ 예측값에 0, 1, 2 외의 값이 있습니다. 클리핑합니다.")
        y_pred = np.clip(y_pred, 0, 2).astype(int)
    
    # ==========================================================================
    # Part 1: Multi-class Classification (기존)
    # ==========================================================================
    print("\n" + "="*70)
    print("Part 1: Multi-class Classification (BAD / MEDIUM / GOOD)")
    print("="*70)
    
    # Accuracy
    test_score = model.score(X_test_scaled, y_test)
    print(f"\n📊 Test Accuracy: {test_score:.4f}")
    
    # Classification Report
    print(f"\n📊 Classification Report:")
    target_names = ['BAD', 'MEDIUM', 'GOOD']
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    
    # Confusion Matrix
    print(f"\n📊 Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print("Predicted →")
    cm_df = pd.DataFrame(cm, 
                         index=['True:BAD', 'True:MEDIUM', 'True:GOOD'],
                         columns=['Pred:BAD', 'Pred:MEDIUM', 'Pred:GOOD'])
    print(cm_df)
    
    # Macro Average Metrics
    precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    print(f"\n📊 Macro Average (3-class):")
    print(f"   - Precision: {precision_macro:.4f}")
    print(f"   - Recall (Sensitivity): {recall_macro:.4f}")
    print(f"   - F1 Score: {f1_macro:.4f}")
    
    # ==========================================================================
    # Part 2: Binary Classification (투자 관점 - NEW!)
    # ==========================================================================
    print("\n" + "="*70)
    print("Part 2: Binary Classification (GOOD vs NOT_GOOD) - 투자 관점")
    print("="*70)
    print("💡 투자 의사결정: 'GOOD (수익 15%+)' 카드를 얼마나 잘 찾는가?")
    
    # Binary 변환
    y_test_binary = (y_test == 2).astype(int)  # GOOD=1, 나머지=0
    y_pred_binary = (y_pred == 2).astype(int)
    
    # y_pred_proba에서 GOOD 클래스 확률 추출
    if y_pred_proba.shape[1] >= 3:
        y_proba_good = y_pred_proba[:, 2]  # GOOD 클래스 확률
    else:
        print("   ⚠️ 확률 행렬에 GOOD 클래스가 없습니다.")
        y_proba_good = np.zeros(len(y_test))
    
    # Binary Confusion Matrix
    cm_binary = confusion_matrix(y_test_binary, y_pred_binary)
    print(f"\n📊 Binary Confusion Matrix:")
    tn, fp, fn, tp = cm_binary.ravel()
    
    cm_binary_df = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=['True:NOT_GOOD', 'True:GOOD'],
        columns=['Pred:NOT_GOOD', 'Pred:GOOD']
    )
    print(cm_binary_df)
    
    print(f"\n   상세:")
    print(f"   - True Negative (올바르게 제외): {tn:>5} ✅")
    print(f"   - False Positive (잘못 추천):   {fp:>5} ❌ (손실 위험)")
    print(f"   - False Negative (놓친 기회):   {fn:>5} 😢 (수익 기회 손실)")
    print(f"   - True Positive (올바르게 추천): {tp:>5} ✅ (수익!)")
    
    # Binary Metrics
    precision_binary = precision_score(y_test_binary, y_pred_binary, zero_division=0)
    recall_binary = recall_score(y_test_binary, y_pred_binary, zero_division=0)
    f1_binary = f1_score(y_test_binary, y_pred_binary, zero_division=0)
    
    print(f"\n📊 Binary Classification Metrics:")
    print(f"   - Precision: {precision_binary:.4f}")
    print(f"     → 모델이 GOOD라고 예측한 것 중 실제 GOOD 비율")
    print(f"     → 추천 카드의 {precision_binary*100:.1f}%가 진짜 수익 카드")
    
    print(f"\n   - Recall (Sensitivity/TPR): {recall_binary:.4f}")
    print(f"     → 실제 GOOD 카드 중 모델이 찾아낸 비율")
    print(f"     → 수익 카드의 {recall_binary*100:.1f}%를 발견")
    
    print(f"\n   - F1 Score: {f1_binary:.4f}")
    print(f"     → Precision과 Recall의 조화평균")
    
    # Specificity (TNR)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"\n   - Specificity (TNR): {specificity:.4f}")
    print(f"     → 실제 NOT_GOOD 카드를 올바르게 제외한 비율")
    print(f"     → 손실 카드의 {specificity*100:.1f}%를 회피")
    
    # ==========================================================================
    # Part 3: ROC-AUC Analysis (NEW!)
    # ==========================================================================
    print("\n" + "="*70)
    print("Part 3: ROC-AUC Analysis")
    print("="*70)
    
    try:
        # ROC-AUC 계산
        roc_auc = roc_auc_score(y_test_binary, y_proba_good)
        fpr, tpr, thresholds = roc_curve(y_test_binary, y_proba_good)
        
        print(f"\n📊 ROC-AUC Score: {roc_auc:.4f}")
        
        # ROC-AUC 해석
        if roc_auc < 0.5:
            print(f"   ❌ {roc_auc:.2f}: 랜덤보다 나쁨! 모델이 반대로 예측")
        elif roc_auc < 0.6:
            print(f"   ⚠️ {roc_auc:.2f}: 거의 랜덤 수준 (No Skill)")
        elif roc_auc < 0.7:
            print(f"   🤔 {roc_auc:.2f}: 성능 낮음, 개선 필요")
        elif roc_auc < 0.8:
            print(f"   ✅ {roc_auc:.2f}: 보통 수준, 실전 사용 가능")
        elif roc_auc < 0.9:
            print(f"   ✅ {roc_auc:.2f}: 좋은 성능")
        else:
            print(f"   ✅✅ {roc_auc:.2f}: 매우 우수한 성능!")
        
        print(f"\n   → GOOD 카드를 NOT_GOOD 카드보다 높은 점수로 매길 확률: {roc_auc*100:.1f}%")
        
        # Optimal Threshold 찾기 (Youden's J statistic)
        j_scores = tpr - fpr
        optimal_idx = np.argmax(j_scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_tpr = tpr[optimal_idx]
        optimal_fpr = fpr[optimal_idx]
        
        print(f"\n📊 Optimal Threshold (Youden's J):")
        print(f"   - Threshold: {optimal_threshold:.4f}")
        print(f"   - TPR (Sensitivity): {optimal_tpr:.4f}")
        print(f"   - FPR (1-Specificity): {optimal_fpr:.4f}")
        print(f"   - J Score: {j_scores[optimal_idx]:.4f}")
        
    except Exception as e:
        print(f"\n❌ ROC-AUC 계산 실패: {str(e)}")
        roc_auc = None
        fpr, tpr, thresholds = None, None, None
    
    # ==========================================================================
    # Part 4: 투자 의사결정 해석
    # ==========================================================================
    print("\n" + "="*70)
    print("Part 4: 투자 의사결정 해석")
    print("="*70)
    
    # Precision 해석
    if precision_binary < 0.4:
        print(f"\n💀 Precision {precision_binary:.2f}:")
        print(f"   → 추천의 60% 이상이 실패 (매우 위험)")
    elif precision_binary < 0.6:
        print(f"\n⚠️ Precision {precision_binary:.2f}:")
        print(f"   → 추천의 절반 가까이가 실패 (위험)")
    elif precision_binary < 0.7:
        print(f"\n🤔 Precision {precision_binary:.2f}:")
        print(f"   → 추천 신뢰도 보통 수준")
    else:
        print(f"\n✅ Precision {precision_binary:.2f}:")
        print(f"   → 추천 카드의 대부분이 수익")
    
    # Recall 해석
    if recall_binary < 0.4:
        print(f"\n💀 Recall {recall_binary:.2f}:")
        print(f"   → 수익 카드의 60% 이상을 놓침")
    elif recall_binary < 0.6:
        print(f"\n⚠️ Recall {recall_binary:.2f}:")
        print(f"   → 수익 기회의 절반 가까이를 놓침")
    elif recall_binary < 0.7:
        print(f"\n🤔 Recall {recall_binary:.2f}:")
        print(f"   → 수익 기회의 상당 부분 놓침")
    else:
        print(f"\n✅ Recall {recall_binary:.2f}:")
        print(f"   → 수익 카드 대부분을 발견")
    
    # F1 해석
    if f1_binary < 0.5:
        print(f"\n💀 F1 Score {f1_binary:.2f}:")
        print(f"   → 전체적으로 성능 매우 낮음")
    elif f1_binary < 0.6:
        print(f"\n⚠️ F1 Score {f1_binary:.2f}:")
        print(f"   → 전체적으로 성능 낮음")
    elif f1_binary < 0.7:
        print(f"\n🤔 F1 Score {f1_binary:.2f}:")
        print(f"   → 보통 수준")
    else:
        print(f"\n✅ F1 Score {f1_binary:.2f}:")
        print(f"   → 좋은 균형")
    
    # ==========================================================================
    # Part 5: 비즈니스 시뮬레이션
    # ==========================================================================
    print("\n" + "="*70)
    print("Part 5: 비즈니스 시뮬레이션")
    print("="*70)
    
    total_cards = 100
    positive_rate = y_test_binary.sum() / len(y_test_binary)
    predicted_positive_rate = y_pred_binary.sum() / len(y_pred_binary)
    
    # 실제 시뮬레이션
    cards_recommended = int(total_cards * predicted_positive_rate)
    cards_actually_good = int(cards_recommended * precision_binary)
    cards_wasted = cards_recommended - cards_actually_good
    
    total_good_in_market = int(total_cards * positive_rate)
    cards_found = int(total_good_in_market * recall_binary)
    cards_missed = total_good_in_market - cards_found
    
    print(f"\n💼 100장 투자 시나리오:")
    print(f"\n   시장 상황:")
    print(f"   - 전체 카드: 100장")
    print(f"   - 실제 수익 카드: {total_good_in_market}장 (15%+ 상승)")
    
    print(f"\n   모델 사용 시:")
    print(f"   - 모델 추천: {cards_recommended}장")
    print(f"   - 실제 수익: {cards_actually_good}장 ✅")
    print(f"   - 실패 (손실/정체): {cards_wasted}장 ❌")
    print(f"   - 놓친 기회: {cards_missed}장 😢")
    
    print(f"\n   효과:")
    if cards_recommended > 0:
        print(f"   - 추천 성공률: {cards_actually_good/cards_recommended*100:.1f}%")
    print(f"   - 수익 기회 발견률: {cards_found/total_good_in_market*100:.1f}%")
    
    # ==========================================================================
    # Part 6: 목표 달성 확인
    # ==========================================================================
    print("\n" + "="*70)
    print("Part 6: 프로젝트 목표 달성 확인")
    print("="*70)
    
    print(f"\n📊 Multi-class 기준:")
    print(f"   - Precision ≥ 0.60: {'✅' if precision_macro >= 0.60 else '❌'} ({precision_macro:.4f})")
    print(f"   - Recall ≥ 0.70: {'✅' if recall_macro >= 0.70 else '❌'} ({recall_macro:.4f})")
    print(f"   - F1 Score ≥ 0.65: {'✅' if f1_macro >= 0.65 else '❌'} ({f1_macro:.4f})")
    
    print(f"\n📊 Binary (투자) 기준:")
    print(f"   - Precision ≥ 0.60: {'✅' if precision_binary >= 0.60 else '❌'} ({precision_binary:.4f})")
    print(f"   - Recall ≥ 0.70: {'✅' if recall_binary >= 0.70 else '❌'} ({recall_binary:.4f})")
    print(f"   - F1 Score ≥ 0.65: {'✅' if f1_binary >= 0.65 else '❌'} ({f1_binary:.4f})")
    if roc_auc is not None:
        print(f"   - ROC-AUC ≥ 0.70: {'✅' if roc_auc >= 0.70 else '❌'} ({roc_auc:.4f})")
    
    # ==========================================================================
    # Part 7: Visualization
    # ==========================================================================
    visualize_results_extended(
        cm, cm_binary, 
        fpr, tpr, roc_auc,
        y_test, y_pred, y_pred_proba,
        y_test_binary, y_proba_good,
        model, feature_cols
    )
    
    # 결과 딕셔너리
    results = {
        'multiclass': {
            'accuracy': test_score,
            'precision': precision_macro,
            'recall': recall_macro,
            'f1': f1_macro,
            'confusion_matrix': cm
        },
        'binary': {
            'precision': precision_binary,
            'recall': recall_binary,
            'f1': f1_binary,
            'specificity': specificity,
            'roc_auc': roc_auc,
            'confusion_matrix': cm_binary,
            'optimal_threshold': optimal_threshold if roc_auc else None
        }
    }
    
    return y_pred, y_pred_proba, results


def visualize_results_extended(cm, cm_binary, fpr, tpr, roc_auc,
                                y_test, y_pred, y_pred_proba,
                                y_test_binary, y_proba_good,
                                model, feature_cols):
    """
    확장된 결과 시각화 (ROC Curve 포함)
    """
    print("\n🎨 결과 시각화 중...")
    
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Multi-class Confusion Matrix
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['BAD', 'MEDIUM', 'GOOD'],
                yticklabels=['BAD', 'MEDIUM', 'GOOD'])
    ax1.set_title('Multi-class Confusion Matrix', fontsize=12, fontweight='bold')
    ax1.set_ylabel('True Label')
    ax1.set_xlabel('Predicted Label')
    
    # 2. Binary Confusion Matrix
    ax2 = fig.add_subplot(gs[0, 1])
    sns.heatmap(cm_binary, annot=True, fmt='d', cmap='RdYlGn', ax=ax2,
                xticklabels=['NOT_GOOD', 'GOOD'],
                yticklabels=['NOT_GOOD', 'GOOD'])
    ax2.set_title('Binary Confusion Matrix\n(Investment View)', 
                  fontsize=12, fontweight='bold')
    ax2.set_ylabel('True Label')
    ax2.set_xlabel('Predicted Label')
    
    # 3. ROC Curve
    ax3 = fig.add_subplot(gs[0, 2])
    if fpr is not None and tpr is not None:
        ax3.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC={roc_auc:.4f})')
        ax3.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax3.set_xlabel('False Positive Rate')
        ax3.set_ylabel('True Positive Rate (Sensitivity)')
        ax3.set_title('ROC Curve (GOOD vs REST)', fontsize=12, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # 4. Precision-Recall Curve
    ax4 = fig.add_subplot(gs[1, 0])
    from sklearn.metrics import precision_recall_curve
    precision_curve, recall_curve, _ = precision_recall_curve(y_test_binary, y_proba_good)
    ax4.plot(recall_curve, precision_curve, linewidth=2)
    ax4.set_xlabel('Recall')
    ax4.set_ylabel('Precision')
    ax4.set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Feature Importance
    ax5 = fig.add_subplot(gs[1, 1])
    if model.theta_.shape[0] >= 3:
        feature_importance = np.abs(model.theta_[2] - model.theta_[0])
    else:
        feature_importance = np.abs(model.theta_[-1] - model.theta_[0])
    
    feature_importance = feature_importance / feature_importance.sum()
    sorted_idx = np.argsort(feature_importance)[::-1]
    sorted_features = [feature_cols[i] for i in sorted_idx]
    sorted_importance = feature_importance[sorted_idx]
    
    ax5.barh(range(len(sorted_features)), sorted_importance, color='skyblue', edgecolor='black')
    ax5.set_yticks(range(len(sorted_features)))
    ax5.set_yticklabels(sorted_features)
    ax5.set_xlabel('Relative Importance')
    ax5.set_title('Feature Importance (GOOD vs BAD)', fontsize=12, fontweight='bold')
    ax5.invert_yaxis()
    
    # 6. Probability Distribution
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.hist(y_proba_good[y_test_binary == 0], bins=30, alpha=0.5, label='NOT_GOOD', color='red')
    ax6.hist(y_proba_good[y_test_binary == 1], bins=30, alpha=0.5, label='GOOD', color='green')
    ax6.set_xlabel('Predicted Probability (GOOD)')
    ax6.set_ylabel('Count')
    ax6.set_title('Probability Distribution', fontsize=12, fontweight='bold')
    ax6.legend()
    
    # 7. Class Distribution (Predicted vs True)
    ax7 = fig.add_subplot(gs[2, 0])
    pred_counts = pd.Series(y_pred).value_counts().sort_index()
    true_counts = pd.Series(y_test).value_counts().sort_index()
    
    x = np.arange(3)
    width = 0.35
    ax7.bar(x - width/2, [pred_counts.get(i, 0) for i in range(3)], 
            width, label='Predicted', alpha=0.8)
    ax7.bar(x + width/2, [true_counts.get(i, 0) for i in range(3)], 
            width, label='True', alpha=0.8)
    ax7.set_xlabel('Class')
    ax7.set_ylabel('Count')
    ax7.set_title('Class Distribution', fontsize=12, fontweight='bold')
    ax7.set_xticks(x)
    ax7.set_xticklabels(['BAD', 'MEDIUM', 'GOOD'])
    ax7.legend()
    
    # 8. Per-Class Performance
    ax8 = fig.add_subplot(gs[2, 1])
    from sklearn.metrics import precision_recall_fscore_support
    precision_per_class, recall_per_class, f1_per_class, _ = \
        precision_recall_fscore_support(y_test, y_pred, average=None, zero_division=0)
    
    x = np.arange(len(precision_per_class))
    width = 0.25
    ax8.bar(x - width, precision_per_class, width, label='Precision', alpha=0.8)
    ax8.bar(x, recall_per_class, width, label='Recall', alpha=0.8)
    ax8.bar(x + width, f1_per_class, width, label='F1', alpha=0.8)
    ax8.set_xlabel('Class')
    ax8.set_ylabel('Score')
    ax8.set_title('Per-Class Performance', fontsize=12, fontweight='bold')
    ax8.set_xticks(x)
    ax8.set_xticklabels(['BAD', 'MEDIUM', 'GOOD'][:len(x)])
    ax8.legend()
    ax8.grid(True, alpha=0.3, axis='y')
    
    # 9. Threshold Analysis
    ax9 = fig.add_subplot(gs[2, 2])
    if fpr is not None and tpr is not None:
        from sklearn.metrics import precision_recall_curve
        precision_curve, recall_curve, thresholds_pr = precision_recall_curve(y_test_binary, y_proba_good)
        
        # Threshold vs Metrics
        thresholds_plot = thresholds_pr[::len(thresholds_pr)//50]  # 샘플링
        precision_plot = precision_curve[::len(precision_curve)//50]
        recall_plot = recall_curve[::len(recall_curve)//50]
        
        ax9.plot(thresholds_plot, precision_plot[:len(thresholds_plot)], label='Precision', linewidth=2)
        ax9.plot(thresholds_plot, recall_plot[:len(thresholds_plot)], label='Recall', linewidth=2)
        ax9.set_xlabel('Threshold')
        ax9.set_ylabel('Score')
        ax9.set_title('Threshold vs Metrics', fontsize=12, fontweight='bold')
        ax9.legend()
        ax9.grid(True, alpha=0.3)
    
    plt.savefig('step2_model_evaluation_extended.png', dpi=300, bbox_inches='tight')
    print("   ✅ 시각화 저장: step2_model_evaluation_extended.png")
    plt.close()


# =============================================================================
# 메인 실행 함수
# =============================================================================

def main(input_filepath='charizard_prices_cleaned.csv'):
    """
    Step 2 전체 파이프라인 실행
    """
    print("\n" + "="*80)
    print("📦 Step 2: Content-Based 모델 구축 시작")
    print("="*80)
    print(f"⏰ 시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 2.1 데이터 로드
        df = load_cleaned_data(input_filepath)
        
        # 2.2 Feature Engineering
        df_features, feature_cols = create_features(df)
        
        # 2.3 Target Variable 생성
        df_with_target = create_target_variable(df_features, feature_cols)
        
        if len(df_with_target) == 0:
            print("\n❌ 유효한 데이터가 없어 중단합니다.")
            return None, None, None, None
        
        # 2.4 Train/Val/Test Split
        (X_train, y_train, train_df), (X_val, y_val, val_df), (X_test, y_test, test_df) = \
            split_data(df_with_target, feature_cols)
        
        # 2.5 모델 학습
        model, scaler = train_naive_bayes(X_train, y_train, X_val, y_val)
        
        if model is None:
            print("\n❌ 모델 학습 실패")
            return None, None, None, None
    
        # 2.6 모델 평가 (확장 버전 사용)
        y_pred, y_pred_proba, results = evaluate_model_extended(
            model, scaler, X_test, y_test, test_df, feature_cols
        )
        
        # 결과 저장
        if results is not None:
            results_df = pd.DataFrame([{
                # Multi-class
                'accuracy': results['multiclass']['accuracy'],
                'precision_macro': results['multiclass']['precision'],
                'recall_macro': results['multiclass']['recall'],
                'f1_macro': results['multiclass']['f1'],
                # Binary
                'precision_binary': results['binary']['precision'],
                'recall_binary': results['binary']['recall'],
                'f1_binary': results['binary']['f1'],
                'roc_auc': results['binary']['roc_auc'],
                'specificity': results['binary']['specificity']
            }])
            results_df.to_csv('step2_evaluation_metrics.csv', index=False)
            print("   ✅ 평가 메트릭 저장: step2_evaluation_metrics.csv")

        
        # 모델 저장 (pickle)
        import pickle
        with open('step2_naive_bayes_model.pkl', 'wb') as f:
            pickle.dump({'model': model, 'scaler': scaler, 'feature_cols': feature_cols}, f)
        print("   ✅ 모델 저장: step2_naive_bayes_model.pkl")
        
        print("\n" + "="*80)
        print("✅ Step 2 완료!")
        print("="*80)
        print(f"⏰ 종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return model, scaler, feature_cols, test_results if y_pred is not None else None
        
    except Exception as e:
        print(f"\n❌ 오류 발생: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None, None


# =============================================================================
# 실행
# =============================================================================

if __name__ == "__main__":
    # Step 2 실행
    result = main('charizard_prices_cleaned.csv')
    
    if result[3] is not None:
        model, scaler, feature_cols, test_results = result
        
        print("\n" + "="*80)
        print("📊 Test 예측 결과 샘플 (처음 10개):")
        print("="*80)
        display_cols = ['Card_ID', 'Date', 'Price', 'return_3m', 'target_label', 'predicted_label']
        if 'predicted_proba_GOOD' in test_results.columns:
            display_cols.append('predicted_proba_GOOD')
        print(test_results[display_cols].head(10))