"""
Pokemon TCG Deck Completion Recommender + Charizard Investment Recommender - Web API
Flask 기반 REST API 서버 (통합 버전)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from recommander import DeckCompletionRecommender
from final_hybrid_recommender_service import HybridRecommenderService
import pandas as pd
import os
import traceback


# ========================================
# 데이터 로드
# ========================================
df = pd.read_csv("cards.csv")
df["name_lower"] = df["name"].str.lower()

app = Flask(__name__)
CORS(app)

# ========================================
# 추천 시스템 초기화 (서버 시작 시 1회)
# ========================================
print("\n" + "="*80)
print("🔄 추천 시스템 초기화 중...")
print("="*80)

# 1. TCG Deck 추천 시스템
try:
    print("\n1️⃣ Pokemon TCG Deck Recommender 로딩...")
    deck_recommender = DeckCompletionRecommender('final_merged_dataset.json')
    print("   ✅ TCG Deck Recommender 준비 완료!")
except Exception as e:
    print(f"   ❌ TCG Deck Recommender 로딩 실패: {str(e)}")
    deck_recommender = None

# 2. Charizard 투자 추천 시스템
try:
    print("\n2️⃣ Charizard Investment Recommender 로딩...")
    investment_recommender = HybridRecommenderService()
    print("   ✅ Investment Recommender 준비 완료!")
except Exception as e:
    print(f"   ❌ Investment Recommender 로딩 실패: {str(e)}")
    investment_recommender = None

print("\n" + "="*80)
print("✅ 모든 추천 시스템 준비 완료!")
print("="*80 + "\n")


# ========================================
# 공통 API
# ========================================

@app.route('/health', methods=['GET'])
def health_check():
    """서버 상태 확인"""
    return jsonify({
        'status': 'healthy',
        'message': 'Pokemon Multi-Service Recommender API is running',
        'version': '2.0.0',
        'services': {
            'deck_completion': deck_recommender is not None,
            'investment': investment_recommender is not None
        }
    })


import ast
@app.route("/search")
def search():
    query = request.args.get("card", "").strip().lower()

    matched = df[df["name_lower"].str.contains(query, na=False)]

    results = []
    for _, row in matched.iterrows():
        img = row["small_image_source"]

        # small_image_source가 문자열 형태의 리스트라면 파싱
        if isinstance(img, str):
            try:
                img_list = ast.literal_eval(img)  # "['url']" → ['url']
                img = img_list[0] if isinstance(img_list, list) else img_list
            except:
                pass

        results.append({
            "name": row["name"],
            "image": img  # 문자열 URL만 전달!
        })

    return jsonify({"results": results})

# ========================================
# SECTION 1: TCG Deck Completion APIs
# ========================================

@app.route('/api/deck/recommend', methods=['POST'])
def deck_recommend():
    """
    TCG 덱 완성 추천
    
    Request Body:
    {
        "user_cards": ["Gardevoir ex", "Ralts", "Kirlia"],
        "target_archetype": "Gardevoir Jellicent",  // Optional
        "top_k": 10,
        "auto_detect": true
    }
    """
    if deck_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Deck recommender service is not available'
        }), 503
    
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No JSON data provided'
            }), 400
        
        user_cards = data.get('user_cards', [])
        if not user_cards or not isinstance(user_cards, list):
            return jsonify({
                'success': False,
                'error': 'user_cards must be a non-empty list'
            }), 400
        
        target_archetype = data.get('target_archetype', None)
        top_k = data.get('top_k', 10)
        auto_detect = data.get('auto_detect', True)
        
        user_cards_set = set(user_cards)
        detected_archetype = None
        similarity = None
        
        # 자동 추론
        if target_archetype is None and auto_detect:
            try:
                detected_archetype, similarity = deck_recommender.auto_detect_archetype(
                    user_cards_set,
                    min_cards=3
                )
                target_archetype = detected_archetype
            except ValueError as e:
                return jsonify({
                    'success': False,
                    'error': f'Auto-detection failed: {str(e)}',
                    'suggestion': 'Please provide at least 3 cards or specify target_archetype'
                }), 400
        
        # 현재 완성도
        completion_before = deck_recommender.calculate_deck_completion(
            user_cards_set,
            target_archetype
        )
        
        # 추천 실행
        recommendations = deck_recommender.recommend(
            user_cards=user_cards_set,
            target_archetype=target_archetype,
            top_k=top_k,
            similar_deck_count=5
        )
        
        # 추천 후 완성도
        recommended_cards = {card for card, _, _ in recommendations}
        updated_cards = user_cards_set.union(recommended_cards)
        completion_after = deck_recommender.calculate_deck_completion(
            updated_cards,
            target_archetype
        )
        
        response = {
            'success': True,
            'archetype': target_archetype,
            'recommendations': [
                {
                    'rank': i + 1,
                    'card_name': card,
                    'score': float(score),
                    'adoption_rate': float(details['adoption_rate']),
                    'avg_count': float(details['avg_count']),
                    'appears_in_similar': details['appears_in_similar']
                }
                for i, (card, score, details) in enumerate(recommendations)
            ],
            'completion': {
                'before': {
                    'overall': float(completion_before['completion_rate']),
                    'essential': float(completion_before['essential_completion']),
                    'owned_cards': completion_before['owned_cards'],
                    'total_cards': completion_before['total_cards']
                },
                'after': {
                    'overall': float(completion_after['completion_rate']),
                    'essential': float(completion_after['essential_completion']),
                    'owned_cards': completion_after['owned_cards'],
                    'total_cards': completion_after['total_cards']
                },
                'improvement': {
                    'overall': float(completion_after['completion_rate'] - completion_before['completion_rate']),
                    'essential': float(completion_after['essential_completion'] - completion_before['essential_completion'])
                }
            }
        }
        
        if detected_archetype:
            response['auto_detected'] = True
            response['detected_archetype'] = detected_archetype
            response['similarity'] = float(similarity)
        else:
            response['auto_detected'] = False
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


@app.route('/api/deck/archetypes', methods=['GET'])
def get_archetypes():
    """아키타입 목록 조회"""
    if deck_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Deck recommender service is not available'
        }), 503
    
    try:
        archetypes = {}
        for deck in deck_recommender.parser.decks:
            arch = deck['archetype']
            archetypes[arch] = archetypes.get(arch, 0) + 1
        
        archetype_list = [
            {'name': name, 'deck_count': count}
            for name, count in archetypes.items()
        ]
        
        return jsonify({
            'success': True,
            'archetypes': archetype_list,
            'total_archetypes': len(archetype_list)
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/deck/completion', methods=['POST'])
def get_deck_completion():
    """덱 완성도 조회"""
    if deck_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Deck recommender service is not available'
        }), 503
    
    try:
        data = request.get_json()
        
        user_cards = data.get('user_cards', [])
        target_archetype = data.get('target_archetype', None)
        
        if not user_cards:
            return jsonify({
                'success': False,
                'error': 'user_cards is required'
            }), 400
        
        user_cards_set = set(user_cards)
        
        # 자동 추론
        if target_archetype is None:
            target_archetype, similarity = deck_recommender.auto_detect_archetype(
                user_cards_set,
                min_cards=3
            )
        
        # 완성도 계산
        completion = deck_recommender.calculate_deck_completion(
            user_cards_set,
            target_archetype
        )
        
        return jsonify({
            'success': True,
            'archetype': target_archetype,
            'completion': {
                'overall': float(completion['completion_rate']),
                'essential': float(completion['essential_completion']),
                'owned_cards': completion['owned_cards'],
                'total_cards': completion['total_cards'],
                'owned_essential': completion['owned_essential'],
                'total_essential': completion['total_essential']
            },
            'missing_essential': list(completion['missing_essential'])
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/deck/detect-archetype', methods=['POST'])
def detect_archetype():
    """아키타입 자동 추론"""
    if deck_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Deck recommender service is not available'
        }), 503
    
    try:
        data = request.get_json()
        user_cards = data.get('user_cards', [])
        
        if not user_cards or len(user_cards) < 3:
            return jsonify({
                'success': False,
                'error': 'At least 3 cards required for detection'
            }), 400
        
        user_cards_set = set(user_cards)
        
        detected_archetype, similarity = deck_recommender.auto_detect_archetype(
            user_cards_set,
            min_cards=3
        )
        
        # 모든 후보 계산
        available_archetypes = list(set(d['archetype'] for d in deck_recommender.parser.decks))
        archetype_scores = []
        
        for archetype in available_archetypes:
            archetype_decks = deck_recommender.parser.get_archetype_decks(archetype)
            similarities = [
                deck_recommender.calculate_deck_similarity(user_cards_set, deck['cards'])
                for deck in archetype_decks
            ]
            avg_sim = sum(similarities) / len(similarities) if similarities else 0.0
            archetype_scores.append({
                'archetype': archetype,
                'similarity': float(avg_sim),
                'deck_count': len(archetype_decks)
            })
        
        archetype_scores.sort(key=lambda x: x['similarity'], reverse=True)
        
        return jsonify({
            'success': True,
            'detected_archetype': detected_archetype,
            'similarity': float(similarity),
            'all_candidates': archetype_scores[:5]
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/deck/similar-decks', methods=['POST'])
def get_similar_decks():
    """유사 덱 조회"""
    if deck_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Deck recommender service is not available'
        }), 503
    
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({
                'success': False,
                'error': 'No JSON data provided'
            }), 400
        
        user_cards = data.get('user_cards', [])
        if not user_cards or not isinstance(user_cards, list):
            return jsonify({
                'success': False,
                'error': 'user_cards must be a non-empty list'
            }), 400
        
        target_archetype = data.get('target_archetype', None)
        top_k = data.get('top_k', 5)
        
        user_cards_set = set(user_cards)
        auto_detected = False
        similarity_score = None
        
        # 자동 추론
        if target_archetype is None:
            try:
                target_archetype, similarity_score = deck_recommender.auto_detect_archetype(
                    user_cards_set,
                    min_cards=3
                )
                auto_detected = True
            except ValueError as e:
                return jsonify({
                    'success': False,
                    'error': f'Auto-detection failed: {str(e)}'
                }), 400
        
        # 유사한 덱 찾기
        similar_decks = deck_recommender.find_similar_decks(
            user_cards_set,
            target_archetype,
            top_k=top_k
        )
        
        if not similar_decks:
            return jsonify({
                'success': False,
                'error': f'No decks found for archetype: {target_archetype}'
            }), 404
        
        essential_cards = deck_recommender.parser.get_essential_cards(
            target_archetype,
            threshold=70
        )
        
        deck_results = []
        total_completion = 0.0
        
        for rank, (deck, similarity) in enumerate(similar_decks, 1):
            deck_cards = deck['cards']
            owned_in_deck = user_cards_set.intersection(deck_cards)
            missing_in_deck = deck_cards - user_cards_set
            
            completion_rate = len(owned_in_deck) / len(deck_cards) if deck_cards else 0.0
            
            essential_in_deck = deck_cards.intersection(essential_cards)
            owned_essential = user_cards_set.intersection(essential_in_deck)
            essential_completion = (
                len(owned_essential) / len(essential_in_deck) 
                if essential_in_deck else 0.0
            )
            
            total_completion += completion_rate
            
            missing_cards_detail = []
            for card in sorted(missing_in_deck):
                card_count = deck['card_counts'].get(card, 1)
                is_essential = card in essential_cards
                
                missing_cards_detail.append({
                    'card_name': card,
                    'count': card_count,
                    'is_essential': is_essential
                })
            
            deck_info = {
                'rank': rank,
                'player': deck.get('player', 'Unknown'),
                'placement': deck.get('placement', 'N/A'),
                'date': deck.get('date', 'N/A'),
                'tournament': deck.get('tournament', 'N/A'),
                'similarity': float(similarity),
                'completion': {
                    'overall': float(completion_rate),
                    'essential': float(essential_completion),
                    'owned_cards': len(owned_in_deck),
                    'total_cards': len(deck_cards),
                    'missing_count': len(missing_in_deck),
                    'owned_essential': len(owned_essential),
                    'total_essential': len(essential_in_deck)
                },
                'missing_cards': missing_cards_detail[:10]
            }
            
            deck_results.append(deck_info)
        
        avg_completion = total_completion / len(similar_decks) if similar_decks else 0.0
        best_similarity = similar_decks[0][1] if similar_decks else 0.0
        
        response = {
            'success': True,
            'archetype': target_archetype,
            'auto_detected': auto_detected,
            'similar_decks': deck_results,
            'user_stats': {
                'total_cards': len(user_cards_set),
                'average_completion': float(avg_completion),
                'best_match_similarity': float(best_similarity),
                'decks_analyzed': len(similar_decks)
            }
        }
        
        if auto_detected:
            response['detection_similarity'] = float(similarity_score)
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500


# ========================================
# SECTION 2: Charizard Investment APIs
# ========================================
@app.route('/api/investment/recommend', methods=['POST'])
def investment_recommend():
    """Charizard 카드 투자 추천"""
    if investment_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Investment recommender service is not available'
        }), 503
    
    try:
        # 방법 1: force=True 사용 (Content-Type 체크 무시)
        data = request.get_json(force=True, silent=True)
        
        # 방법 2: Content-Type 명시적 체크 후 처리
        if not data:
            # Content-Type이 없거나 JSON 파싱 실패 시
            content_type = request.headers.get('Content-Type', '')
            if 'application/json' not in content_type:
                return jsonify({
                    'success': False,
                    'error': 'Content-Type must be application/json',
                    'received_content_type': content_type
                }), 400
            
            return jsonify({
                'success': False,
                'error': 'Invalid JSON data'
            }), 400
        
        # 파라미터 추출 (기본값 설정)
        budget = data.get('budget', 10000)
        risk_preference = data.get('risk_preference', 'medium')
        owned_cards = data.get('owned_cards', [])
        top_k = data.get('top_k', 10)
        content_weight = data.get('content_weight', 0.6)
        apriori_weight = data.get('apriori_weight', 0.3)
        momentum_weight = data.get('momentum_weight', 0.1)
        
        # 추천 생성
        result = investment_recommender.get_recommendations(
            budget=budget,
            risk_preference=risk_preference,
            owned_cards=owned_cards,
            top_k=top_k,
            content_weight=content_weight,
            apriori_weight=apriori_weight,
            momentum_weight=momentum_weight
        )
        
        result['success'] = True
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'traceback': traceback.format_exc()
        }), 500
    

@app.route('/api/investment/cards/<card_id>/analysis', methods=['GET'])
def investment_card_analysis(card_id):
    """
    특정 카드 상세 분석
    
    Response:
    {
        "success": true,
        "card_id": "card_001",
        "card_name": "Expedition Charizard Grade 10",
        "current_price": 4270.0,
        "historical_prices": [...],
        "investment_score": 0.82,
        "features": {...},
        "risk_assessment": {...}
    }
    """
    if investment_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Investment recommender service is not available'
        }), 503
    
    try:
        analysis = investment_recommender.analyze_card(card_id)
        analysis['success'] = True
        return jsonify(analysis), 200
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 404
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/investment/cards', methods=['GET'])
def get_investment_cards():
    """
    투자 가능한 카드 목록 조회
    
    Query Params:
    - grade: 8, 9.5, 10
    - min_price: 1000
    - max_price: 10000
    - sort_by: price, roi_3m, risk
    - order: asc, desc
    - page: 1
    - per_page: 20
    """
    if investment_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Investment recommender service is not available'
        }), 503
    
    try:
        # 파라미터 파싱
        grade = request.args.get('grade')
        min_price = request.args.get('min_price', type=float)
        max_price = request.args.get('max_price', type=float)
        sort_by = request.args.get('sort_by', 'final_score')
        order = request.args.get('order', 'desc')
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        
        # 최신 데이터 가져오기
        df = investment_recommender.df
        latest_date = df['Date'].max()
        df_latest = df[df['Date'] == latest_date].copy()
        
        # 필터링
        if grade:
            df_latest = df_latest[df_latest['Grade'].astype(str) == str(grade)]
        
        if min_price is not None:
            df_latest = df_latest[df_latest['Price'] >= min_price]
        
        if max_price is not None:
            df_latest = df_latest[df_latest['Price'] <= max_price]
        
        # 정렬
        ascending = (order == 'asc')
        if sort_by in df_latest.columns:
            df_latest = df_latest.sort_values(sort_by, ascending=ascending)
        
        # 페이지네이션
        total = len(df_latest)
        start = (page - 1) * per_page
        end = start + per_page
        df_page = df_latest.iloc[start:end]
        
        # 결과 구성
        cards = []
        for _, row in df_page.iterrows():
            cards.append({
                'card_id': row['Card_ID'],
                'card_name': row.get('Product Name', 'N/A'),
                'grade': row.get('Grade', 'N/A'),
                'price': float(row['Price']),
                'final_score': float(row.get('final_score', 0.0)),
                'content_score': float(row.get('content_score', 0.0)),
                'apriori_score': float(row.get('apriori_score', 0.0)),
                'momentum_score': float(row.get('momentum_score', 0.0))
            })
        
        return jsonify({
            'success': True,
            'cards': cards,
            'total': total,
            'page': page,
            'per_page': per_page,
            'total_pages': (total + per_page - 1) // per_page
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/investment/backtest', methods=['POST'])
def run_backtest():
    """
    백테스팅 시뮬레이션
    
    Request Body:
    {
        "start_date": "2022-01-01",
        "end_date": "2023-12-31",
        "initial_budget": 10000,
        "strategy": "hybrid",
        "rebalance_frequency": "monthly"
    }
    
    Response:
    {
        "success": true,
        "total_roi": 0.34,
        "annual_roi": 0.32,
        "sharpe_ratio": 1.68,
        "max_drawdown": 0.15,
        "win_rate": 0.73,
        "monthly_returns": [...],
        "portfolio_evolution": [...]
    }
    """
    if investment_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Investment recommender service is not available'
        }), 503
    
    try:
        data = request.json
        
        # TODO: 백테스팅 로직 구현
        # 현재는 Mock 데이터 반환
        
        return jsonify({
            'success': True,
            'message': 'Backtesting feature coming soon',
            'total_roi': 0.34,
            'annual_roi': 0.32,
            'sharpe_ratio': 1.68,
            'max_drawdown': 0.15,
            'win_rate': 0.73
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/investment/market/stats', methods=['GET'])
def get_market_stats():
    """
    시장 통계 조회
    
    Response:
    {
        "success": true,
        "market_trend": "bullish",
        "avg_growth_3m": 0.12,
        "total_cards": 200,
        "top_performing_cards": [...],
        "risk_distribution": {...}
    }
    """
    if investment_recommender is None:
        return jsonify({
            'success': False,
            'error': 'Investment recommender service is not available'
        }), 503
    
    try:
        df = investment_recommender.df
        latest_date = df['Date'].max()
        df_latest = df[df['Date'] == latest_date]
        
        # 기본 통계
        total_cards = len(df_latest)
        avg_price = df_latest['Price'].mean()
        
        # Top performing cards (final_score 기준)
        if 'final_score' in df_latest.columns:
            top_cards = df_latest.nlargest(5, 'final_score')[
                ['Card_ID', 'Price', 'final_score']
            ].to_dict('records')
        else:
            top_cards = []
        
        # Risk distribution
        risk_dist = {'low': 0, 'medium': 0, 'high': 0}
        if 'volatility' in df_latest.columns:
            for _, row in df_latest.iterrows():
                vol = row.get('volatility', 0.2)
                if vol < 0.2:
                    risk_dist['low'] += 1
                elif vol < 0.4:
                    risk_dist['medium'] += 1
                else:
                    risk_dist['high'] += 1
        
        return jsonify({
            'success': True,
            'market_trend': 'bullish',  # TODO: 실제 계산
            'avg_growth_3m': 0.12,  # TODO: 실제 계산
            'total_cards': int(total_cards),
            'average_price': float(avg_price),
            'top_performing_cards': top_cards,
            'risk_distribution': risk_dist,
            'last_updated': latest_date.isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ========================================
# 메인
# ========================================

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'True').lower() == 'true'
    
    print("\n" + "="*80)
    print("🚀 Pokemon Multi-Service Recommender API")
    print("="*80)
    print(f"🌐 Server running on: http://localhost:{port}")
    print(f"\n📖 API Endpoints:")
    print(f"\n[Common]")
    print(f"   - GET  /health                              : Health check")
    print(f"   - GET  /search                              : Card search")
    print(f"\n[TCG Deck Completion]")
    print(f"   - POST /api/deck/recommend                  : Get deck recommendations")
    print(f"   - GET  /api/deck/archetypes                 : List all archetypes")
    print(f"   - POST /api/deck/completion                 : Check deck completion")
    print(f"   - POST /api/deck/detect-archetype           : Auto-detect archetype")
    print(f"   - POST /api/deck/similar-decks              : Find similar decks")
    print(f"\n[Charizard Investment]")
    print(f"   - POST /api/investment/recommend            : Get investment recommendations")
    print(f"   - GET  /api/investment/cards/<id>/analysis  : Analyze specific card")
    print(f"   - GET  /api/investment/cards                : List investment cards")
    print(f"   - POST /api/investment/backtest             : Run backtest simulation")
    print(f"   - GET  /api/investment/market/stats         : Get market statistics")
    print("="*80 + "\n")
    
    app.run(
        host='0.0.0.0',
        port=port,
        debug=debug
    )