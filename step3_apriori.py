"""
Step 3: Apriori Association Rules + Hybrid Recommender (Fixed Version)
- Transaction 데이터 구성 (월별 상승 카드)
- Apriori 알고리즘 실행 (메모리 최적화)
- Association Rules 추출
- Hybrid Recommender 구축 (Content-Based + Apriori + Momentum)
- 최종 추천 생성
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
from collections import Counter
import pickle
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# =============================================================================
# 3.1 데이터 로드
# =============================================================================

def load_data_and_model():
    """
    Step 1의 정제 데이터와 Step 2의 모델 로드
    """
    print("="*80)
    print("3.1 데이터 및 모델 로드")
    print("="*80)
    
    # Step 1 데이터 로드
    df = pd.read_csv('charizard_prices_cleaned.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    print(f"\n✅ 정제 데이터 로드 완료:")
    print(f"   - Shape: {df.shape}")
    print(f"   - 기간: {df['Date'].min()} ~ {df['Date'].max()}")
    print(f"   - Columns: {list(df.columns)}")
    
    # Step 2 모델 로드
    try:
        with open('step2_naive_bayes_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        model = model_data['model']
        scaler = model_data['scaler']
        feature_cols = model_data['feature_cols']
        
        print(f"\n✅ Naive Bayes 모델 로드 완료:")
        print(f"   - Feature 수: {len(feature_cols)}")
        print(f"   - Features: {feature_cols}")
        
    except FileNotFoundError:
        print(f"\n⚠️ 모델 파일을 찾을 수 없습니다. Hybrid에서 Content-Based 제외됩니다.")
        model = None
        scaler = None
        feature_cols = None
    
    return df, model, scaler, feature_cols


# =============================================================================
# 3.2 Transaction 데이터 구성
# =============================================================================

def create_transactions(df, growth_threshold=0.15):
    """
    Transaction 데이터 구성:
    - 각 월별로 growth_threshold 이상 오른 카드들을 하나의 Transaction으로
    - 예: 2022-01월에 15% 이상 오른 카드들 = Transaction_2022_01
    
    Parameters:
    - growth_threshold: 상승률 기준 (기본 15%)
    """
    print("\n" + "="*80)
    print("3.2 Transaction 데이터 구성")
    print("="*80)
    
    print(f"\n🔧 월별 성장률 계산 중 (Threshold: {growth_threshold*100}%)...")
    
    df_trans = df.copy()
    df_trans = df_trans.sort_values(['Card_ID', 'Date']).reset_index(drop=True)
    
    # 각 카드별 월별 성장률 계산
    df_trans['price_1m_ago'] = df_trans.groupby('Card_ID')['Price'].shift(1)
    df_trans['growth_1m'] = (df_trans['Price'] - df_trans['price_1m_ago']) / df_trans['price_1m_ago']
    df_trans['growth_1m'] = df_trans['growth_1m'].replace([np.inf, -np.inf], np.nan)
    
    # YearMonth 추출
    df_trans['YearMonth'] = df_trans['Date'].dt.to_period('M')
    
    # Threshold 이상 오른 카드만 필터링
    df_rising = df_trans[df_trans['growth_1m'] >= growth_threshold].copy()
    
    print(f"\n📊 상승 카드 통계:")
    print(f"   - 전체 레코드: {len(df_trans):,}")
    print(f"   - {growth_threshold*100}% 이상 상승: {len(df_rising):,} ({len(df_rising)/len(df_trans)*100:.2f}%)")
    
    # Transaction 구성: {YearMonth: [Card_IDs]}
    transactions = {}
    
    for ym in df_rising['YearMonth'].unique():
        cards = df_rising[df_rising['YearMonth'] == ym]['Card_ID'].unique().tolist()
        if len(cards) > 0:  # 빈 transaction 제외
            transactions[str(ym)] = cards
    
    print(f"\n📊 Transaction 통계:")
    print(f"   - 총 Transaction 수: {len(transactions)}")
    if len(transactions) > 0:
        trans_sizes = [len(v) for v in transactions.values()]
        print(f"   - 평균 카드 수/Transaction: {np.mean(trans_sizes):.2f}")
        print(f"   - 최대 카드 수/Transaction: {max(trans_sizes)}")
        print(f"   - 최소 카드 수/Transaction: {min(trans_sizes)}")
    
    # 샘플 출력
    print(f"\n📊 Transaction 샘플 (처음 3개):")
    for i, (ym, cards) in enumerate(list(transactions.items())[:3]):
        preview = cards[:5] if len(cards) > 5 else cards
        print(f"   {ym}: {len(cards)} cards - {preview}...")
    
    return transactions, df_rising


# =============================================================================
# 3.3 Apriori 알고리즘 실행 (메모리 최적화)
# =============================================================================

def run_apriori(transactions, min_support=0.20, min_confidence=0.50):
    """
    Apriori 알고리즘 실행 (메모리 최적화 버전):
    - Frequent Itemsets 찾기
    - Association Rules 추출
    
    Parameters:
    - min_support: 최소 지지도 (기본 20%)
    - min_confidence: 최소 신뢰도 (기본 50%)
    """
    print("\n" + "="*80)
    print("3.3 Apriori 알고리즘 실행 (메모리 최적화)")
    print("="*80)
    
    print(f"\n🔧 파라미터:")
    print(f"   - min_support: {min_support} ({min_support*100}%)")
    print(f"   - min_confidence: {min_confidence} ({min_confidence*100}%)")
    
    # Transaction을 리스트로 변환
    transaction_list = list(transactions.values())
    
    if len(transaction_list) == 0:
        print("\n⚠️ Transaction이 비어있습니다.")
        return None, None
    
    # 메모리 절약을 위해 빈도수가 낮은 아이템 제거
    print(f"\n🔧 아이템 빈도 분석 중...")
    all_items = [item for trans in transaction_list for item in trans]
    item_counts = Counter(all_items)
    min_item_count = max(2, int(len(transaction_list) * min_support))
    
    frequent_items = {item for item, count in item_counts.items() if count >= min_item_count}
    print(f"   - 전체 고유 아이템: {len(item_counts)}")
    print(f"   - 빈도 기준 통과 ({min_item_count}회 이상): {len(frequent_items)}")
    
    if len(frequent_items) == 0:
        print(f"\n⚠️ min_support가 너무 높습니다. 빈도 기준을 통과한 아이템이 없습니다.")
        return None, None
    
    # 빈도 높은 아이템만 포함하도록 transaction 필터링
    filtered_transactions = [[item for item in trans if item in frequent_items] 
                            for trans in transaction_list]
    filtered_transactions = [trans for trans in filtered_transactions if len(trans) > 0]
    
    print(f"   - 필터링 후 Transaction 수: {len(filtered_transactions)}")
    
    if len(filtered_transactions) < 2:
        print(f"\n⚠️ 유효한 Transaction이 부족합니다.")
        return None, None
    
    # TransactionEncoder로 one-hot 인코딩
    print(f"\n🔧 Transaction Encoding 중...")
    te = TransactionEncoder()
    te_ary = te.fit(filtered_transactions).transform(filtered_transactions)
    df_encoded = pd.DataFrame(te_ary, columns=te.columns_)
    
    print(f"   ✅ Encoding 완료:")
    print(f"   - Transaction 수: {len(df_encoded)}")
    print(f"   - 고유 아이템 수: {len(te.columns_)}")
    print(f"   - 예상 메모리 사용량: ~{df_encoded.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    # Apriori 실행 (메모리 최적화)
    print(f"\n🔧 Apriori 실행 중 (max_len=3으로 제한)...")
    try:
        frequent_itemsets = apriori(
            df_encoded, 
            min_support=min_support, 
            use_colnames=True,
            low_memory=True,  # 메모리 최적화
            max_len=3  # 최대 itemset 크기 제한
        )
        
        if len(frequent_itemsets) == 0:
            print(f"\n⚠️ Frequent Itemsets가 발견되지 않았습니다. min_support를 낮춰보세요.")
            return None, None
        
        print(f"   ✅ Frequent Itemsets 발견: {len(frequent_itemsets)}")
        
        # Itemset 크기별 통계
        frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(lambda x: len(x))
        print(f"\n📊 Frequent Itemsets 크기별 분포:")
        print(frequent_itemsets['length'].value_counts().sort_index())
        
        # Top 10 Frequent Itemsets
        print(f"\n📊 Top 10 Frequent Itemsets:")
        top_itemsets = frequent_itemsets.nlargest(min(10, len(frequent_itemsets)), 'support')
        for idx, row in top_itemsets.iterrows():
            items_str = ', '.join(list(row['itemsets'])[:3])
            if len(list(row['itemsets'])) > 3:
                items_str += '...'
            print(f"   - [{items_str}] (support: {row['support']:.4f})")
        
    except Exception as e:
        print(f"\n❌ Apriori 실행 실패: {str(e)}")
        return None, None
    
    # Association Rules 추출
    print(f"\n🔧 Association Rules 추출 중...")
    try:
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        
        if len(rules) == 0:
            print(f"\n⚠️ Association Rules가 발견되지 않았습니다. min_confidence를 낮춰보세요.")
            return frequent_itemsets, None
        
        print(f"   ✅ Association Rules 발견: {len(rules)}")
        
        # Lift 기준 정렬
        rules = rules.sort_values('lift', ascending=False)
        
        # 통계
        print(f"\n📊 Association Rules 통계:")
        print(f"   - 평균 Confidence: {rules['confidence'].mean():.4f}")
        print(f"   - 평균 Lift: {rules['lift'].mean():.4f}")
        print(f"   - 평균 Support: {rules['support'].mean():.4f}")
        
        # Top 10 Rules
        print(f"\n📊 Top 10 Association Rules (Lift 기준):")
        for idx, row in rules.head(min(10, len(rules))).iterrows():
            antecedents = ', '.join(list(row['antecedents'])[:2])
            consequents = ', '.join(list(row['consequents'])[:2])
            if len(list(row['antecedents'])) > 2:
                antecedents += '...'
            if len(list(row['consequents'])) > 2:
                consequents += '...'
            print(f"   - [{antecedents}] → [{consequents}]")
            print(f"     Supp: {row['support']:.4f}, Conf: {row['confidence']:.4f}, Lift: {row['lift']:.4f}")
        
    except Exception as e:
        print(f"\n❌ Association Rules 추출 실패: {str(e)}")
        return frequent_itemsets, None
    
    return frequent_itemsets, rules


# =============================================================================
# 3.4 Apriori 기반 추천 점수 계산
# =============================================================================

def calculate_apriori_scores(df, rules, recent_months=1):
    """
    Apriori 기반 추천 점수 계산
    """
    print("\n" + "="*80)
    print("3.4 Apriori 기반 추천 점수 계산")
    print("="*80)
    
    df_scored = df.copy()
    
    if rules is None or len(rules) == 0:
        print("\n⚠️ Association Rules가 없습니다. Apriori 점수를 0으로 설정합니다.")
        df_scored['apriori_score'] = 0.0
        return df_scored
    
    print(f"\n🔧 최근 {recent_months}개월 상승 카드 확인 중...")
    
    df_scored = df_scored.sort_values(['Card_ID', 'Date']).reset_index(drop=True)
    
    # 최근 N개월 상승 카드 찾기
    latest_date = df_scored['Date'].max()
    cutoff_date = latest_date - pd.DateOffset(months=recent_months)
    recent_df = df_scored[df_scored['Date'] > cutoff_date].copy()
    
    # 월별 성장률 계산
    recent_df['price_1m_ago'] = recent_df.groupby('Card_ID')['Price'].shift(1)
    recent_df['growth_1m'] = (recent_df['Price'] - recent_df['price_1m_ago']) / recent_df['price_1m_ago']
    recent_df['growth_1m'] = recent_df['growth_1m'].replace([np.inf, -np.inf], np.nan)
    
    # 15% 이상 상승한 카드
    rising_cards = set(recent_df[recent_df['growth_1m'] >= 0.15]['Card_ID'].unique())
    
    print(f"   - 최근 상승 카드: {len(rising_cards)}")
    
    # 각 카드에 대한 Apriori 점수 계산
    apriori_scores = {}
    
    for card in df_scored['Card_ID'].unique():
        score = 0.0
        
        # 이 카드가 consequent인 규칙들 찾기
        for idx, rule in rules.iterrows():
            consequents = set(rule['consequents'])
            
            if card in consequents:
                # antecedent가 최근 상승 카드에 포함되어 있는지 확인
                antecedents = set(rule['antecedents'])
                overlap = antecedents & rising_cards
                
                if len(overlap) > 0:
                    # Confidence와 Lift를 고려한 점수
                    score += rule['confidence'] * rule['lift'] * len(overlap) / len(antecedents)
        
        apriori_scores[card] = score
    
    # 점수를 0-1로 정규화
    max_score = max(apriori_scores.values()) if apriori_scores.values() and max(apriori_scores.values()) > 0 else 1.0
    if max_score > 0:
        apriori_scores = {k: v / max_score for k, v in apriori_scores.items()}
    
    # 데이터프레임에 병합
    df_scored['apriori_score'] = df_scored['Card_ID'].map(apriori_scores).fillna(0.0)
    
    print(f"\n📊 Apriori 점수 통계:")
    print(df_scored['apriori_score'].describe())
    
    print(f"\n📊 Top 10 카드 (Apriori 점수):")
    top_apriori = df_scored.groupby('Card_ID')['apriori_score'].first().nlargest(10)
    for card, score in top_apriori.items():
        print(f"   - {card}: {score:.4f}")
    
    return df_scored


# =============================================================================
# 3.5 Hybrid Recommender 구축 (수정됨)
# =============================================================================

def build_hybrid_recommender(df, model, scaler, feature_cols, content_weight=0.6, 
                              apriori_weight=0.3, momentum_weight=0.1):
    """
    Hybrid Recommender (수정 버전):
    - Content-Based (Naive Bayes) 점수
    - Apriori 점수
    - Momentum (최근 추세) 점수
    """
    print("\n" + "="*80)
    print("3.5 Hybrid Recommender 구축")
    print("="*80)
    
    print(f"\n🔧 가중치 설정:")
    print(f"   - Content-Based: {content_weight*100:.0f}%")
    print(f"   - Apriori: {apriori_weight*100:.0f}%")
    print(f"   - Momentum: {momentum_weight*100:.0f}%")
    
    df_hybrid = df.copy()
    
    # 1. Content-Based 점수 (Naive Bayes P(GOOD))
    if model is not None and scaler is not None and feature_cols is not None:
        print(f"\n🔧 Content-Based 점수 계산 중...")
        
        # 필요한 feature들이 데이터프레임에 있는지 확인
        available_features = [col for col in feature_cols if col in df_hybrid.columns]
        
        if len(available_features) == len(feature_cols):
            # Feature가 있는 데이터만 필터링
            valid_mask = df_hybrid[feature_cols].notna().all(axis=1)
            df_valid = df_hybrid[valid_mask].copy()
            
            if len(df_valid) > 0:
                X = df_valid[feature_cols].values
                X_scaled = scaler.transform(X)
                y_proba = model.predict_proba(X_scaled)
                
                # GOOD 클래스의 확률
                good_idx = 2  # BAD=0, MEDIUM=1, GOOD=2
                if y_proba.shape[1] > good_idx:
                    df_valid['content_score'] = y_proba[:, good_idx]
                else:
                    df_valid['content_score'] = 0.0
                
                # 원본 데이터프레임에 병합
                df_hybrid['content_score'] = 0.0
                df_hybrid.loc[valid_mask, 'content_score'] = df_valid['content_score'].values
                
                print(f"   ✅ Content-Based 점수 계산 완료")
                print(f"   - 유효 레코드: {len(df_valid):,} / {len(df_hybrid):,}")
            else:
                print(f"   ⚠️ 유효한 Feature 데이터가 없습니다.")
                df_hybrid['content_score'] = 0.0
        else:
            print(f"   ⚠️ 필요한 features가 데이터에 없습니다.")
            print(f"   - 필요: {feature_cols}")
            print(f"   - 사용 가능: {available_features}")
            print(f"   - Content-Based 점수를 0으로 설정합니다.")
            df_hybrid['content_score'] = 0.0
    else:
        print(f"   ⚠️ Content-Based 모델이 없습니다. 점수를 0으로 설정합니다.")
        df_hybrid['content_score'] = 0.0
    
    # 2. Momentum 점수
    print(f"\n🔧 Momentum 점수 계산 중...")
    df_hybrid = df_hybrid.sort_values(['Card_ID', 'Date']).reset_index(drop=True)
    
    # 최근 3개월 평균 성장률
    df_hybrid['price_1m_ago'] = df_hybrid.groupby('Card_ID')['Price'].shift(1)
    df_hybrid['growth_1m'] = (df_hybrid['Price'] - df_hybrid['price_1m_ago']) / df_hybrid['price_1m_ago']
    df_hybrid['growth_1m'] = df_hybrid['growth_1m'].replace([np.inf, -np.inf], np.nan)
    df_hybrid['momentum_score'] = df_hybrid.groupby('Card_ID')['growth_1m'].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean()
    )
    df_hybrid['momentum_score'] = df_hybrid['momentum_score'].fillna(0.0)
    
    # 0-1 정규화
    momentum_min = df_hybrid['momentum_score'].min()
    momentum_max = df_hybrid['momentum_score'].max()
    if momentum_max - momentum_min > 0:
        df_hybrid['momentum_score'] = (df_hybrid['momentum_score'] - momentum_min) / (momentum_max - momentum_min)
    else:
        df_hybrid['momentum_score'] = 0.0
    
    print(f"   ✅ Momentum 점수 계산 완료")
    
    # 3. 최종 Hybrid 점수
    print(f"\n🔧 최종 Hybrid 점수 계산 중...")
    df_hybrid['final_score'] = (
        content_weight * df_hybrid['content_score'] +
        apriori_weight * df_hybrid['apriori_score'] +
        momentum_weight * df_hybrid['momentum_score']
    )
    
    print(f"\n📊 점수 통계:")
    print(f"   Content-Based:")
    print(f"      {df_hybrid['content_score'].describe()}")
    print(f"\n   Apriori:")
    print(f"      {df_hybrid['apriori_score'].describe()}")
    print(f"\n   Momentum:")
    print(f"      {df_hybrid['momentum_score'].describe()}")
    print(f"\n   Final:")
    print(f"      {df_hybrid['final_score'].describe()}")
    
    return df_hybrid


# =============================================================================
# 3.6 추천 생성
# =============================================================================

def generate_recommendations(df, budget=10000, top_k=10):
    """
    최종 추천 생성
    """
    print("\n" + "="*80)
    print("3.6 최종 추천 생성")
    print("="*80)
    
    print(f"\n🔧 추천 파라미터:")
    print(f"   - 예산: ${budget:,}")
    print(f"   - 추천 수: {top_k}")
    
    # 최신 데이터만 사용
    latest_date = df['Date'].max()
    df_latest = df[df['Date'] == latest_date].copy()
    
    print(f"\n📊 추천 기준 데이터:")
    print(f"   - 날짜: {latest_date}")
    print(f"   - 카드 수: {len(df_latest)}")
    
    # Final Score 기준 정렬
    df_latest = df_latest.sort_values('final_score', ascending=False)
    
    # 예산 내 추천
    recommendations = []
    total_cost = 0
    
    for idx, row in df_latest.iterrows():
        if total_cost + row['Price'] <= budget and len(recommendations) < top_k:
            recommendations.append({
                'Rank': len(recommendations) + 1,
                'Card_ID': row['Card_ID'],
                'Product_Name': row.get('Product Name', 'N/A'),
                'Grade': row.get('Grade', 'N/A'),
                'Price': row['Price'],
                'Content_Score': row['content_score'],
                'Apriori_Score': row['apriori_score'],
                'Momentum_Score': row['momentum_score'],
                'Final_Score': row['final_score']
            })
            total_cost += row['Price']
    
    df_recommendations = pd.DataFrame(recommendations)
    
    print(f"\n📊 추천 결과:")
    print(f"   - 추천 카드 수: {len(df_recommendations)}")
    print(f"   - 총 투자 금액: ${total_cost:,.2f}")
    print(f"   - 남은 예산: ${budget - total_cost:,.2f}")
    
    if len(df_recommendations) > 0:
        print(f"\n📊 Top {len(df_recommendations)} 추천 카드:")
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', 50)
        print(df_recommendations.to_string(index=False))
    else:
        print(f"\n⚠️ 예산 내에서 추천할 카드가 없습니다.")
    
    return df_recommendations


# =============================================================================
# 3.7 시각화
# =============================================================================

def visualize_hybrid_results(df, df_recommendations, rules):
    """
    Hybrid Recommender 결과 시각화
    """
    print("\n🎨 결과 시각화 중...")
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # 1. 점수 분포 비교
    ax1 = fig.add_subplot(gs[0, 0])
    score_cols = ['content_score', 'apriori_score', 'momentum_score', 'final_score']
    df_latest = df[df['Date'] == df['Date'].max()]
    df_latest[score_cols].hist(bins=30, ax=ax1, alpha=0.7, edgecolor='black')
    ax1.set_title('Score Distributions', fontsize=12, fontweight='bold')
    ax1.legend(score_cols)
    
    # 2. 추천 카드 점수 분해
    ax2 = fig.add_subplot(gs[0, 1])
    if len(df_recommendations) > 0:
        x = np.arange(len(df_recommendations))
        width = 0.25
        
        ax2.bar(x - width, df_recommendations['Content_Score'], width, label='Content', alpha=0.8)
        ax2.bar(x, df_recommendations['Apriori_Score'], width, label='Apriori', alpha=0.8)
        ax2.bar(x + width, df_recommendations['Momentum_Score'], width, label='Momentum', alpha=0.8)
        
        ax2.set_xlabel('Rank')
        ax2.set_ylabel('Score')
        ax2.set_title('Recommended Cards Score Breakdown', fontsize=12, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(df_recommendations['Rank'])
        ax2.legend()
    
    # 3. Final Score vs Price
    ax3 = fig.add_subplot(gs[1, 0])
    scatter = ax3.scatter(df_latest['Price'], df_latest['final_score'], 
                         c=df_latest['final_score'], cmap='RdYlGn', alpha=0.6, s=50)
    if len(df_recommendations) > 0:
        ax3.scatter(df_recommendations['Price'], df_recommendations['Final_Score'], 
                   c='red', marker='*', s=200, edgecolors='black', linewidths=1.5, 
                   label='Recommended', zorder=5)
    ax3.set_xlabel('Price ($)')
    ax3.set_ylabel('Final Score')
    ax3.set_title('Final Score vs Price', fontsize=12, fontweight='bold')
    ax3.set_xscale('log')
    plt.colorbar(scatter, ax=ax3, label='Final Score')
    ax3.legend()
    
    # 4. Grade 분포
    ax4 = fig.add_subplot(gs[1, 1])
    if len(df_recommendations) > 0 and 'Grade' in df_recommendations.columns:
        grade_counts = df_recommendations['Grade'].value_counts()
        if len(grade_counts) > 0:
            ax4.pie(grade_counts, labels=grade_counts.index, autopct='%1.1f%%', startangle=90)
            ax4.set_title('Recommended Cards Grade Distribution', fontsize=12, fontweight='bold')
    
    # 5. Association Rules (Top 20)
    ax5 = fig.add_subplot(gs[2, :])
    if rules is not None and len(rules) > 0:
        top_rules = rules.nlargest(min(20, len(rules)), 'lift')
        scatter = ax5.scatter(top_rules['support'], top_rules['confidence'], 
                   s=top_rules['lift']*100, alpha=0.6, c=top_rules['lift'], cmap='viridis')
        ax5.set_xlabel('Support')
        ax5.set_ylabel('Confidence')
        ax5.set_title('Top Association Rules (bubble size = Lift)', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax5, label='Lift')
    
    plt.savefig('step3_hybrid_recommender.png', dpi=300, bbox_inches='tight')
    print("   ✅ 시각화 저장: step3_hybrid_recommender.png")
    plt.close()

