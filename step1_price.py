"""
Step 1: 데이터 수집 및 전처리
- CSV 로드 및 기본 정보 확인
- 데이터 정제 (결측치, 이상치, 중복 제거)
- EDA (탐색적 데이터 분석)
- Feature Engineering
- 정제된 데이터 저장

데이터 구조:
Product ID, Product Name, Grade, Date, Price
762208, Blaine's Charizard #2, Grade 10, 2021-01-01, 0.0
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정 (필요시)
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# =============================================================================
# 1.1 CSV 파일 로드 및 기본 정보 확인
# =============================================================================

def load_and_inspect_data(filepath):
    """
    CSV 파일 로드 및 기본 정보 출력
    """
    print("="*80)
    print("1.1 CSV 파일 로드")
    print("="*80)
    
    df = pd.read_csv(filepath)
    
    print(f"\n✅ 데이터 로드 완료: {filepath}")
    print(f"   - Shape: {df.shape}")
    print(f"   - Columns: {df.columns.tolist()}\n")
    
    print("-" * 80)
    print("📊 첫 10개 레코드:")
    print(df.head(10))
    
    print("\n" + "-" * 80)
    print("📊 데이터 타입 및 결측치 정보:")
    print(df.info())
    
    print("\n" + "-" * 80)
    print("📊 수치형 데이터 통계:")
    print(df.describe())
    
    print("\n" + "-" * 80)
    print("📊 결측치 개수:")
    print(df.isnull().sum())
    
    print("\n" + "-" * 80)
    print("📊 Price == 0 인 레코드 개수:")
    print(f"   {(df['Price'] == 0.0).sum()} / {len(df)} ({(df['Price'] == 0.0).sum() / len(df) * 100:.2f}%)")
    
    return df


# =============================================================================
# 1.2 데이터 정제 (Data Cleaning)
# =============================================================================

def clean_data(df):
    """
    데이터 정제:
    - Price == 0 처리 (해당 월에 거래가 없었던 것으로 간주하여 제거)
    - Date 변환
    - 이상치 제거
    - 중복 제거
    - 정렬
    """
    print("\n" + "="*80)
    print("1.2 데이터 정제 (Data Cleaning)")
    print("="*80)
    
    df_clean = df.copy()
    original_shape = df_clean.shape
    
    # 1. 결측치 확인
    print("\n🔧 결측치 확인:")
    print(df_clean.isnull().sum())
    null_count = df_clean.isnull().sum().sum()
    if null_count > 0:
        print(f"   ⚠️ 결측치 {null_count}개 발견 - 제거합니다.")
        df_clean = df_clean.dropna()
    else:
        print("   ✅ 결측치 없음")
    
    # 2. Date 컬럼을 datetime으로 변환
    print("\n🔧 Date 컬럼 변환 중...")
    df_clean['Date'] = pd.to_datetime(df_clean['Date'])
    print("   ✅ Date 타입:", df_clean['Date'].dtype)
    
    # 3. Price == 0 제거 (해당 월에 거래가 없었던 것으로 간주)
    print("\n🔧 Price == 0 제거 (거래 없음):")
    print(f"   제거 전: {df_clean.shape[0]:,} rows")
    zero_price_count = (df_clean['Price'] == 0.0).sum()
    print(f"   Price == 0: {zero_price_count:,} rows ({zero_price_count / df_clean.shape[0] * 100:.2f}%)")
    df_clean = df_clean[df_clean['Price'] > 0]
    print(f"   제거 후: {df_clean.shape[0]:,} rows")
    
    # 4. 이상치 제거 (Price > 100,000)
    print("\n🔧 가격 이상치 제거 (Price > $100,000):")
    outlier_count = (df_clean['Price'] > 100000).sum()
    if outlier_count > 0:
        print(f"   ⚠️ 이상치 {outlier_count}개 발견 - 제거합니다.")
        df_clean = df_clean[df_clean['Price'] <= 100000]
    else:
        print("   ✅ 이상치 없음")
    
    # 5. 중복 제거 (같은 Product ID, Grade, Date)
    print("\n🔧 중복 제거:")
    print(f"   제거 전: {df_clean.shape[0]:,} rows")
    df_clean = df_clean.drop_duplicates(subset=['Product ID', 'Grade', 'Date'], keep='last')
    print(f"   제거 후: {df_clean.shape[0]:,} rows")
    
    # 6. Product Name과 Grade 결합하여 고유 식별자 생성
    print("\n🔧 고유 식별자 생성 (Product Name + Grade)...")
    df_clean['Card_ID'] = df_clean['Grade'] + '|' + df_clean['Product Name']
    print(f"   ✅ Card_ID 컬럼 생성 완료")
    print(f"   - 고유 카드 수: {df_clean['Card_ID'].nunique()}")
    
    # 7. 정렬 (Card_ID, Date 순)
    df_clean = df_clean.sort_values(['Card_ID', 'Date']).reset_index(drop=True)
    
    # 8. 정제 결과 요약
    removed_rows = original_shape[0] - df_clean.shape[0]
    print("\n" + "-" * 80)
    print(f"✅ 데이터 정제 완료:")
    print(f"   - 원본: {original_shape[0]:,} rows")
    print(f"   - 정제 후: {df_clean.shape[0]:,} rows")
    print(f"   - 제거됨: {removed_rows:,} rows ({removed_rows/original_shape[0]*100:.2f}%)")
    
    return df_clean


# =============================================================================
# 1.3 탐색적 데이터 분석 (EDA)
# =============================================================================

def perform_eda(df):
    """
    탐색적 데이터 분석:
    - 카드별 거래량
    - Grade별 통계
    - Product별 통계
    - 시계열 시각화
    - 월별 거래량
    """
    print("\n" + "="*80)
    print("1.3 탐색적 데이터 분석 (EDA)")
    print("="*80)
    
    # 1. 기본 통계
    print("\n📊 데이터 기본 정보:")
    print(f"   - 총 레코드 수: {len(df):,}")
    print(f"   - 고유 Product 수: {df['Product Name'].nunique()}")
    print(f"   - 고유 Grade 수: {df['Grade'].nunique()}")
    print(f"   - 고유 Card (Product+Grade) 수: {df['Card_ID'].nunique()}")
    
    # 2. Grade별 통계
    print("\n📊 Grade별 카드 수:")
    grade_counts = df['Grade'].value_counts().sort_index()
    print(grade_counts)
    
    print("\n📊 Grade별 가격 통계:")
    grade_stats = df.groupby('Grade')['Price'].describe()
    print(grade_stats)
    
    # 3. Product별 거래량 (Top 10)
    print("\n📊 Product별 거래량 (Top 10):")
    product_counts = df['Product Name'].value_counts().head(10)
    print(product_counts)
    
    # 4. Card_ID별 거래량 (Top 10)
    print("\n📊 Card별 거래량 (Top 10):")
    card_counts = df['Card_ID'].value_counts().head(10)
    print(card_counts)
    
    # 5. 시계열 분석
    print("\n📊 데이터 기간:")
    print(f"   - 시작: {df['Date'].min()}")
    print(f"   - 종료: {df['Date'].max()}")
    print(f"   - 기간: {(df['Date'].max() - df['Date'].min()).days} 일 ({(df['Date'].max() - df['Date'].min()).days / 30:.1f} 개월)")
    
    # 6. 월별 거래량
    df['YearMonth'] = df['Date'].dt.to_period('M')
    monthly_counts = df.groupby('YearMonth').size()
    print("\n📊 월별 거래량:")
    print(monthly_counts)
    
    # 7. Sparsity 분석
    unique_cards = df['Card_ID'].nunique()
    unique_months = df['YearMonth'].nunique()
    total_possible = unique_cards * unique_months
    actual_records = len(df)
    sparsity = (1 - actual_records / total_possible) * 100
    
    print("\n📊 데이터 Sparsity 분석:")
    print(f"   - 고유 카드 수: {unique_cards}")
    print(f"   - 데이터 기간: {unique_months} 개월")
    print(f"   - 가능한 최대 레코드: {total_possible:,} (카드 × 개월)")
    print(f"   - 실제 레코드: {actual_records:,}")
    print(f"   - Sparsity: {sparsity:.2f}%")
    print(f"   - 평균 거래 빈도: {actual_records / unique_cards:.1f} 개월/카드")
    
    # 8. 시각화
    visualize_eda(df, card_counts, monthly_counts, grade_counts)
    
    return df


def visualize_eda(df, card_counts, monthly_counts, grade_counts):
    """
    EDA 시각화
    """
    print("\n🎨 시각화 생성 중...")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Grade별 카드 수
    ax1 = axes[0, 0]
    grade_counts.plot(kind='bar', ax=ax1, color='skyblue', edgecolor='black')
    ax1.set_title('Number of Cards by Grade', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Grade')
    ax1.set_ylabel('Count')
    ax1.tick_params(axis='x', rotation=45)
    for i, v in enumerate(grade_counts):
        ax1.text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    # 2. Grade별 가격 분포 (Boxplot)
    ax2 = axes[0, 1]
    df.boxplot(column='Price', by='Grade', ax=ax2)
    ax2.set_title('Price Distribution by Grade', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Grade')
    ax2.set_ylabel('Price ($)')
    plt.sca(ax2)
    plt.xticks(rotation=0)
    ax2.get_figure().suptitle('')  # 기본 제목 제거
    
    # 3. 월별 거래량
    ax3 = axes[1, 0]
    monthly_counts.plot(kind='line', ax=ax3, marker='o', color='green', linewidth=2)
    ax3.set_title('Monthly Transaction Volume', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Month')
    ax3.set_ylabel('Transaction Count')
    ax3.grid(True, alpha=0.3)
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
    
    # 4. 가격 분포 (히스토그램)
    ax4 = axes[1, 1]
    df['Price'].hist(bins=50, ax=ax4, color='coral', edgecolor='black')
    ax4.set_title('Overall Price Distribution', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Price ($)')
    ax4.set_ylabel('Frequency')
    median_price = df['Price'].median()
    mean_price = df['Price'].mean()
    ax4.axvline(median_price, color='red', linestyle='--', linewidth=2, label=f'Median: ${median_price:,.0f}')
    ax4.axvline(mean_price, color='blue', linestyle='--', linewidth=2, label=f'Mean: ${mean_price:,.0f}')
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('eda_summary.png', dpi=300, bbox_inches='tight')
    print("   ✅ 시각화 저장: eda_summary.png")
    plt.show()
    
    # 추가: 상위 3개 카드의 가격 추이
    print("\n🎨 상위 3개 카드 가격 추이 시각화 중...")
    sample_cards = df['Card_ID'].value_counts().head(3).index
    
    fig, axes = plt.subplots(len(sample_cards), 1, figsize=(14, 4*len(sample_cards)))
    if len(sample_cards) == 1:
        axes = [axes]
    
    for idx, card in enumerate(sample_cards):
        card_data = df[df['Card_ID'] == card].sort_values('Date')
        axes[idx].plot(card_data['Date'], card_data['Price'], marker='o', linewidth=2, markersize=6)
        axes[idx].set_title(f'{card} - Price Trend', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Date')
        axes[idx].set_ylabel('Price ($)')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].tick_params(axis='x', rotation=45)
        
        # 통계 추가
        mean_price = card_data['Price'].mean()
        axes[idx].axhline(mean_price, color='red', linestyle='--', alpha=0.7, label=f'Mean: ${mean_price:,.0f}')
        axes[idx].legend()
    
    plt.tight_layout()
    plt.savefig('sample_card_trends.png', dpi=300, bbox_inches='tight')
    print("   ✅ 시각화 저장: sample_card_trends.png")
    plt.show()


# =============================================================================
# 1.4 Feature Engineering (기초)
# =============================================================================

def feature_engineering(df):
    """
    Feature Engineering:
    - 월별 집계는 이미 되어 있음 (한 카드당 월 1회 거래)
    - 추가 feature는 Step 2에서 생성 예정
    """
    print("\n" + "="*80)
    print("1.4 Feature Engineering (기초)")
    print("="*80)
    
    df_fe = df.copy()
    
    # 1. 컬럼 재정렬 및 선택
    print("\n🔧 최종 컬럼 정리 중...")
    df_final = df_fe[[
        'Product ID',
        'Product Name', 
        'Grade',
        'Card_ID',
        'Date',
        'YearMonth',
        'Price'
    ]].copy()
    
    print(f"   ✅ 최종 컬럼: {df_final.columns.tolist()}")
    
    # 2. 기본 통계
    print("\n📊 최종 데이터 요약:")
    print(f"   - 총 레코드: {len(df_final):,}")
    print(f"   - 고유 카드: {df_final['Card_ID'].nunique()}")
    print(f"   - 데이터 기간: {df_final['YearMonth'].nunique()} 개월")
    print(f"   - 평균 Price: ${df_final['Price'].mean():,.2f}")
    print(f"   - 중앙값 Price: ${df_final['Price'].median():,.2f}")
    
    # 3. Grade별 요약
    print("\n📊 Grade별 요약:")
    grade_summary = df_final.groupby('Grade').agg({
        'Card_ID': 'nunique',
        'Price': ['mean', 'median', 'min', 'max']
    }).round(2)
    print(grade_summary)
    
    return df_final


# =============================================================================
# 1.5 데이터 저장
# =============================================================================

def save_cleaned_data(df, output_path='charizard_prices_cleaned.csv'):
    """
    정제된 데이터 저장
    """
    print("\n" + "="*80)
    print("1.5 데이터 저장")
    print("="*80)
    
    # YearMonth는 저장 시 문자열로 변환
    df_save = df.copy()
    df_save['YearMonth'] = df_save['YearMonth'].astype(str)
    
    df_save.to_csv(output_path, index=False)
    
    print(f"\n✅ 정제된 데이터 저장 완료: {output_path}")
    print(f"   - Shape: {df_save.shape}")
    print(f"   - Size: {df_save.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    print(f"   - Columns: {df_save.columns.tolist()}")
    
    return output_path


# =============================================================================
# 메인 실행 함수
# =============================================================================

def main(input_filepath):
    """
    Step 1 전체 파이프라인 실행
    """
    print("\n" + "="*80)
    print("📦 Step 1: 데이터 수집 및 전처리 시작")
    print("="*80)
    print(f"⏰ 시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1.1 데이터 로드
    df_raw = load_and_inspect_data(input_filepath)
    
    # 1.2 데이터 정제
    df_clean = clean_data(df_raw)
    
    # 1.3 EDA
    df_eda = perform_eda(df_clean)
    
    # 1.4 Feature Engineering
    df_final = feature_engineering(df_eda)
    
    # 1.5 저장
    output_path = save_cleaned_data(df_final)
    
    print("\n" + "="*80)
    print("✅ Step 1 완료!")
    print("="*80)
    print(f"⏰ 종료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\n📁 출력 파일:")
    print(f"   - {output_path}")
    print(f"   - eda_summary.png")
    print(f"   - sample_card_trends.png")
    
    print(f"\n📊 최종 데이터 정보:")
    print(f"   - 총 레코드: {len(df_final):,}")
    print(f"   - 고유 카드: {df_final['Card_ID'].nunique()}")
    print(f"   - Grade 종류: {df_final['Grade'].nunique()}")
    print(f"   - 데이터 기간: {df_final['Date'].min()} ~ {df_final['Date'].max()}")
    
    return df_final


# =============================================================================
# 실행
# =============================================================================

if __name__ == "__main__":
    # CSV 파일 경로 지정
    INPUT_CSV = 'pokemon_price_history_full.csv'  # ← 실제 파일 경로로 수정
    
    # Step 1 실행
    df_result = main(INPUT_CSV)
    
    # 결과 미리보기
    print("\n" + "="*80)
    print("📊 최종 데이터 미리보기 (처음 20행):")
    print("="*80)
    print(df_result.head(20))
    
    print("\n📊 각 Grade별 샘플 (각 3개):")
    for grade in df_result['Grade'].unique():
        print(f"\n--- {grade} ---")
        print(df_result[df_result['Grade'] == grade].head(3))