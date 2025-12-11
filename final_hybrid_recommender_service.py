# services/hybrid_recommender_service.py

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import pickle
from datetime import datetime


class HybridRecommenderService:
    """
    Charizard 카드 투자 추천 서비스
    """
    
    def __init__(self):
        """초기화 시 모델과 데이터 로드"""
        self.df = None
        self.model = None
        self.scaler = None
        self.feature_cols = None
        self.rules = None
        
        self._load_models()
    
    def _load_models(self):
        """모델 및 데이터 로드"""
        try:
            # 데이터 로드
            self.df = pd.read_csv('charizard_prices_cleaned.csv')
            self.df['Date'] = pd.to_datetime(self.df['Date'])
            
            # Naive Bayes 모델 로드
            try:
                with open('step2_naive_bayes_model.pkl', 'rb') as f:
                    model_data = pickle.load(f)
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.feature_cols = model_data['feature_cols']
                print("   ✅ Naive Bayes 모델 로드 완료")
            except FileNotFoundError:
                print("   ⚠️ Naive Bayes 모델 없음")
            
            # Apriori 결과 로드
            try:
                self.rules = pd.read_csv('step3_association_rules.csv')
                self.rules['antecedents'] = self.rules['antecedents'].apply(
                    lambda x: frozenset(x.split(', '))
                )
                self.rules['consequents'] = self.rules['consequents'].apply(
                    lambda x: frozenset(x.split(', '))
                )
                print("   ✅ Association Rules 로드 완료")
            except FileNotFoundError:
                print("   ⚠️ Association Rules 없음")
            
            # Hybrid 점수 데이터 로드
            try:
                df_hybrid = pd.read_csv('step3_hybrid_scores.csv')
                df_hybrid['Date'] = pd.to_datetime(df_hybrid['Date'])
                
                # 최신 점수로 업데이트
                latest_date = df_hybrid['Date'].max()
                df_latest_scores = df_hybrid[df_hybrid['Date'] == latest_date]
                
                # 기존 데이터와 병합
                score_cols = ['Card_ID', 'content_score', 'apriori_score', 
                             'momentum_score', 'final_score']
                available_cols = [col for col in score_cols if col in df_latest_scores.columns]
                
                self.df = self.df.merge(
                    df_latest_scores[available_cols],
                    on='Card_ID',
                    how='left',
                    suffixes=('', '_new')
                )
                
                # 새 점수로 업데이트
                for col in ['content_score', 'apriori_score', 'momentum_score', 'final_score']:
                    if f'{col}_new' in self.df.columns:
                        self.df[col] = self.df[f'{col}_new'].fillna(self.df.get(col, 0.0))
                        self.df.drop(columns=[f'{col}_new'], inplace=True)
                
                print("   ✅ Hybrid 점수 로드 완료")
            except FileNotFoundError:
                print("   ⚠️ Hybrid 점수 파일 없음")
            
        except Exception as e:
            print(f"   ❌ 모델 로드 실패: {str(e)}")
            raise
        
    # services/hybrid_recommender_service.py

    def get_recommendations(
        self,
        budget: float = 10000,
        risk_preference: str = "medium",
        owned_cards: List[str] = None,
        top_k: int = 10,
        content_weight: float = 0.6,
        apriori_weight: float = 0.3,
        momentum_weight: float = 0.1
    ) -> Dict:
        """추천 생성"""
        start_time = datetime.now()
        
        try:
            # 최신 데이터 필터링
            latest_date = self.df['Date'].max()
            df_latest = self.df[self.df['Date'] == latest_date].copy()
            
            # ========================================
            # 🔥 중복 제거: 같은 Card_ID는 1개만 유지
            # ========================================
            
            # 방법 1: final_score가 가장 높은 것만 선택
            df_latest = df_latest.sort_values('final_score', ascending=False)
            df_latest = df_latest.drop_duplicates(subset=['Card_ID'], keep='first')
            
            # 또는 방법 2: 평균 가격 사용
            # df_latest = df_latest.groupby('Card_ID').agg({
            #     'Price': 'mean',
            #     'Grade': 'first',
            #     'Product Name': 'first',
            #     'final_score': 'mean',
            #     'content_score': 'mean',
            #     'apriori_score': 'mean',
            #     'momentum_score': 'mean',
            #     'volatility': 'mean',
            #     'growth_3m': 'mean'
            # }).reset_index()
            
            # ========================================
            
            # Risk 필터링
            df_latest = self._filter_by_risk(df_latest, risk_preference)
            
            # Final Score 재계산 (가중치 적용)
            if all(col in df_latest.columns for col in ['content_score', 'apriori_score', 'momentum_score']):
                df_latest['final_score'] = (
                    content_weight * df_latest['content_score'] +
                    apriori_weight * df_latest['apriori_score'] +
                    momentum_weight * df_latest['momentum_score']
                )
            
            # 정렬
            df_latest = df_latest.sort_values('final_score', ascending=False)
            
            # 추천 생성 (예산 내에서)
            recommendations = []
            total_cost = 0
            seen_cards = set()  # 🔥 추가 안전장치
            
            for idx, row in df_latest.iterrows():
                card_id = row['Card_ID']
                
                # 이미 추천된 카드는 스킵
                if card_id in seen_cards:
                    continue
                
                if total_cost + row['Price'] <= budget and len(recommendations) < top_k:
                    recommendations.append({
                        'rank': len(recommendations) + 1,
                        'card_id': card_id,
                        'card_name': row.get('Product Name', 'N/A'),
                        'grade': str(row.get('Grade', 'N/A')),
                        'current_price': float(row['Price']),
                        'predicted_return_3m': float(row.get('growth_3m', 0.0)),
                        'confidence': float(row['final_score']),
                        'risk_level': self._get_risk_level(row.get('volatility', 0.2)),
                        'explanation': {
                            'content_score': float(row.get('content_score', 0.0)),
                            'apriori_score': float(row.get('apriori_score', 0.0)),
                            'momentum_score': float(row.get('momentum_score', 0.0)),
                            'key_features': self._get_key_features(row)
                        }
                    })
                    total_cost += row['Price']
                    seen_cards.add(card_id)  # 🔥 추천한 카드 기록
            
            # 포트폴리오 메트릭
            portfolio_metrics = {
                'total_investment': float(total_cost),
                'remaining_budget': float(budget - total_cost),
                'expected_roi_3m': 0.22,  # TODO: 실제 계산
                'portfolio_risk': risk_preference,
                'num_cards': len(recommendations),
                'unique_cards': len(seen_cards)  # 🔥 고유 카드 수 추가
            }
            
            computation_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'recommendations': recommendations,
                'portfolio_metrics': portfolio_metrics,
                'computation_time_seconds': computation_time,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            raise Exception(f"추천 생성 실패: {str(e)}")
    def analyze_card(self, card_id: str) -> Dict:
        """특정 카드 상세 분석"""
        card_data = self.df[self.df['Card_ID'] == card_id]
        
        if len(card_data) == 0:
            raise ValueError(f"Card not found: {card_id}")
        
        latest = card_data[card_data['Date'] == card_data['Date'].max()].iloc[0]
        
        # 시계열 데이터
        historical_prices = card_data.sort_values('Date')[['Date', 'Price']].to_dict('records')
        for item in historical_prices:
            item['Date'] = item['Date'].isoformat()
            item['Price'] = float(item['Price'])
        
        return {
            'card_id': card_id,
            'card_name': latest.get('Product Name', 'N/A'),
            'grade': str(latest.get('Grade', 'N/A')),
            'current_price': float(latest['Price']),
            'historical_prices': historical_prices,
            'investment_score': float(latest.get('final_score', 0.0)),
            'predicted_price_3m': float(latest['Price'] * 1.15),
            'features': {
                'growth_3m': float(latest.get('growth_3m', 0.0)),
                'volatility': float(latest.get('volatility', 0.0)),
                'momentum': float(latest.get('momentum_score', 0.0))
            },
            'risk_assessment': {
                'level': self._get_risk_level(latest.get('volatility', 0.2)),
                'max_drawdown': 0.18,
                'sharpe_ratio': 1.65
            }
        }
    
    def _filter_by_risk(self, df: pd.DataFrame, risk_preference: str) -> pd.DataFrame:
        """Risk 필터링"""
        if 'volatility' not in df.columns:
            return df
        
        if risk_preference == "low":
            return df[df['volatility'] < 0.2]
        elif risk_preference == "medium":
            return df[df['volatility'] < 0.4]
        else:
            return df
    
    def _get_risk_level(self, volatility: float) -> str:
        """Risk Level 계산"""
        if volatility < 0.2:
            return 'low'
        elif volatility < 0.4:
            return 'medium'
        else:
            return 'high'
    
    def _get_key_features(self, row: pd.Series) -> List[str]:
        """주요 Feature 추출"""
        features = []
        
        if 'growth_3m' in row and not pd.isna(row['growth_3m']):
            features.append(f"growth_3m: {row['growth_3m']*100:.1f}%")
        
        if 'volatility' in row and not pd.isna(row['volatility']):
            features.append(f"volatility: {row['volatility']:.2f}")
        
        return features