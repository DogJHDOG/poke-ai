"""
TCG Card Recommendation System - Core Algorithm
Deck Completion Recommender 구현
"""

import json
from typing import Dict, List, Set, Tuple
from collections import defaultdict, Counter
import numpy as np
from deck_parser import DeckParser


class DeckCompletionRecommender:
    """덱 완성 기반 추천 시스템"""
    
    def __init__(self, tournament_data_path: str):
        """
        Args:
            tournament_data_path: tournament JSON 파일 경로
        """
        # 덱 데이터 로드
        self.parser = DeckParser(tournament_data_path)
        self.parser.parse_all_decks()
        
        # 아키타입별 분석 결과 캐싱
        self.archetype_analysis_cache = {}
        
        print(f"✅ 추천 시스템 초기화 완료")
        print(f"   - 총 {len(self.parser.decks)}개 덱 로드")
        print(f"   - 아키타입: {len(self.parser.get_archetype_list())}종류")
    
    
    # ========================================
    # Step 1: 유사도 계산
    # ========================================
    def calculate_deck_similarity(
        self,
        user_cards: Set[str],
        deck_cards: Set[str]
    ) -> float:
        """
        Jaccard Similarity 계산
        
        유사도 = |A ∩ B| / |A ∪ B|
        
        Args:
            user_cards: 사용자 보유 카드
            deck_cards: 덱 카드
        
        Returns:
            0~1 사이 유사도
        """
        if not user_cards or not deck_cards:
            return 0.0
        
        intersection = len(user_cards.intersection(deck_cards))
        union = len(user_cards.union(deck_cards))
        
        return intersection / union if union > 0 else 0.0
    
    
    def find_similar_decks(
        self,
        user_cards: Set[str],
        target_archetype: str,
        top_k: int = 5
    ) -> List[Tuple[Dict, float]]:
        """
        사용자 컬렉션과 유사한 덱 찾기
        
        Args:
            user_cards: 사용자 보유 카드
            target_archetype: 목표 아키타입
            top_k: 상위 몇 개 덱 선택
        
        Returns:
            (덱, 유사도) 튜플 리스트
        """
        archetype_decks = self.parser.get_archetype_decks(target_archetype)
        
        if not archetype_decks:
            print(f"⚠️  '{target_archetype}' 아키타입을 찾을 수 없습니다.")
            return []
        
        # 각 덱과의 유사도 계산
        deck_similarities = []
        for deck in archetype_decks:
            similarity = self.calculate_deck_similarity(user_cards, deck['cards'])
            deck_similarities.append((deck, similarity))
        
        # 유사도 높은 순으로 정렬
        deck_similarities.sort(key=lambda x: x[1], reverse=True)
        
        return deck_similarities[:top_k]
    
    
    # ========================================
    # Step 2: 부족 카드 추출 & 점수화
    # ========================================
    def score_missing_cards(
        self,
        similar_decks: List[Tuple[Dict, float]],
        user_cards: Set[str],
        archetype: str
    ) -> Dict[str, float]:
        """
        부족한 카드의 중요도 점수 계산
        
        점수 = (채택률 * 0.5) + (등장 덱 비율 * 0.3) + (평균 투입 장수/4 * 0.2)
        
        Args:
            similar_decks: 유사한 덱 리스트 [(덱, 유사도)]
            user_cards: 사용자 보유 카드
            archetype: 아키타입명
        
        Returns:
            {카드명: 점수} 딕셔너리
        """
        if not similar_decks:
            return {}
        
        # 아키타입 전체 분석 (채택률 정보)
        if archetype not in self.archetype_analysis_cache:
            self.archetype_analysis_cache[archetype] = \
                self.parser.analyze_archetype(archetype)
        
        archetype_stats = self.archetype_analysis_cache[archetype]
        
        # 유사한 덱들에서 부족한 카드 추출
        card_appearances = Counter()  # 몇 개 덱에 등장하는지
        card_counts = Counter()  # 총 투입 장수
        
        for deck, similarity in similar_decks:
            missing_cards = deck['cards'] - user_cards
            
            for card in missing_cards:
                card_appearances[card] += 1
                card_counts[card] += deck['card_counts'].get(card, 0)
        
        # 점수 계산
        card_scores = {}
        total_similar_decks = len(similar_decks)
        
        for card in card_appearances:
            # 1) 채택률 (전체 아키타입 기준)
            adoption_rate = 0
            if card in archetype_stats:
                adoption_rate = archetype_stats[card]['adoption_rate'] / 100
            
            # 2) 유사 덱 등장 비율
            appearance_ratio = card_appearances[card] / total_similar_decks
            
            # 3) 평균 투입 장수 (정규화: 최대 4장으로 가정)
            avg_count = card_counts[card] / card_appearances[card]
            count_normalized = min(avg_count / 4, 1.0)
            
            # 최종 점수 (가중 합)
            score = (
                adoption_rate * 0.5 +
                appearance_ratio * 0.3 +
                count_normalized * 0.2
            )
            
            card_scores[card] = score
        
        return card_scores
    
    
    # ========================================
    # 자동 아키타입 추론
    # ========================================
    def auto_detect_archetype(
        self,
        user_cards: Set[str],
        min_cards: int = 3
    ) -> Tuple[str, float]:
        """
        사용자 보유 카드로부터 가장 적합한 아키타입 자동 추론
        
        모든 아키타입의 대표 덱들과 유사도를 계산하여
        가장 높은 유사도를 보이는 아키타입을 선택
        
        Args:
            user_cards: 사용자 보유 카드 세트
            min_cards: 최소 카드 수 (이보다 적으면 추론 불가)
        
        Returns:
            (best_archetype, similarity_score) 튜플
        
        Raises:
            ValueError: 카드가 너무 적거나 매칭되는 아키타입이 없을 때
        """
        if len(user_cards) < min_cards:
            raise ValueError(
                f"카드가 너무 적습니다. 최소 {min_cards}장 이상 필요합니다. "
                f"(현재: {len(user_cards)}장)"
            )
        
        print(f"\n{'='*70}")
        print(f"🔍 아키타입 자동 추론")
        print(f"{'='*70}")
        print(f"사용자 보유 카드: {len(user_cards)}종류")
        
        # 사용 가능한 모든 아키타입
        available_archetypes = list(set(d['archetype'] for d in self.parser.decks))
        print(f"분석 대상 아키타입: {len(available_archetypes)}개\n")
        
        best_archetype = None
        best_similarity = 0.0
        archetype_scores = []
        
        # 각 아키타입과 유사도 계산
        for archetype in available_archetypes:
            archetype_decks = self.parser.get_archetype_decks(archetype)
            
            if not archetype_decks:
                continue
            
            # 해당 아키타입의 모든 덱과 유사도 계산
            similarities = []
            for deck in archetype_decks:
                sim = self.calculate_deck_similarity(user_cards, deck['cards'])
                similarities.append(sim)
            
            # 평균 유사도
            avg_similarity = sum(similarities) / len(similarities) if similarities else 0.0
            archetype_scores.append((archetype, avg_similarity, len(archetype_decks)))
            
            # 최고 유사도 업데이트
            if avg_similarity > best_similarity:
                best_similarity = avg_similarity
                best_archetype = archetype
        
        # 유사도 순으로 정렬
        archetype_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 결과 출력
        print("📊 아키타입 유사도 분석 결과:")
        print("-" * 70)
        for i, (arch, sim, deck_count) in enumerate(archetype_scores[:10], 1):
            status = "✅ 선택됨" if arch == best_archetype else ""
            print(f"{i}. {arch:<30} 유사도: {sim:>6.1%} (덱 {deck_count}개) {status}")
        
        if len(archetype_scores) > 10:
            print(f"    ... 외 {len(archetype_scores) - 10}개 아키타입")
        
        if best_similarity < 0.1:
            print(f"\n⚠️ 경고: 모든 아키타입과 유사도가 낮습니다 (최고: {best_similarity:.1%})")
            print("   보유 카드를 더 추가하거나, 다른 덱을 고려해보세요.")
        
        if best_archetype is None:
            raise ValueError("매칭되는 아키타입을 찾을 수 없습니다.")
        
        print(f"\n🎯 추론된 아키타입: {best_archetype} (유사도: {best_similarity:.1%})")
        print(f"{'='*70}\n")
        
        return best_archetype, best_similarity
    
    
    # ========================================
    # Step 3: 추천 생성
    # ========================================
    def recommend(
        self,
        user_cards: Set[str],
        target_archetype: str = None,
        top_k: int = 10,
        similar_deck_count: int = 5,
        auto_detect: bool = True
    ) -> List[Tuple[str, float, Dict]]:
        """
        카드 추천 메인 함수
        
        Args:
            user_cards: 사용자 보유 카드 세트
            target_archetype: 목표 아키타입 (None이면 자동 추론)
            top_k: 추천할 카드 개수
            similar_deck_count: 유사 덱 선택 개수
            auto_detect: target_archetype이 None일 때 자동 추론 여부
        
        Returns:
            [(카드명, 점수, 상세정보)] 리스트
        """
        # 아키타입 자동 추론
        if target_archetype is None:
            if not auto_detect:
                raise ValueError("target_archetype이 None이고 auto_detect=False입니다.")
            
            target_archetype, similarity = self.auto_detect_archetype(user_cards)
        
        print(f"\n{'='*70}")
        print(f"🎯 추천 시작: {target_archetype}")
        print(f"{'='*70}")
        print(f"사용자 보유 카드: {len(user_cards)}종류")
        
        # Step 1: 유사한 덱 찾기
        similar_decks = self.find_similar_decks(
            user_cards,
            target_archetype,
            top_k=similar_deck_count
        )
        
        if not similar_decks:
            print("⚠️  유사한 덱을 찾을 수 없습니다.")
            return []
        
        print(f"\n📊 유사한 덱 {len(similar_decks)}개 발견:")
        for i, (deck, sim) in enumerate(similar_decks, 1):
            print(f"   {i}. {deck['player']:20s} (유사도: {sim:.2%})")
        
        # Step 2: 부족한 카드 점수 계산
        card_scores = self.score_missing_cards(
            similar_decks,
            user_cards,
            target_archetype
        )
        
        if not card_scores:
            print("✅ 이미 모든 필수 카드를 보유하고 있습니다!")
            return []
        
        # Step 3: 점수 높은 순으로 정렬
        sorted_recommendations = sorted(
            card_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        # 상세 정보 추가
        archetype_stats = self.archetype_analysis_cache.get(target_archetype, {})
        
        recommendations = []
        for card, score in sorted_recommendations:
            detail = {
                'score': score,
                'adoption_rate': archetype_stats.get(card, {}).get('adoption_rate', 0),
                'avg_count': archetype_stats.get(card, {}).get('avg_count', 0),
                'appears_in_similar': sum(
                    1 for deck, _ in similar_decks if card in deck['cards']
                )
            }
            recommendations.append((card, score, detail))
        
        return recommendations
    
    
    # ========================================
    # 결과 출력
    # ========================================
    def print_recommendations(
        self,
        recommendations: List[Tuple[str, float, Dict]],
        show_details: bool = True
    ):
        """
        추천 결과 출력
        
        Args:
            recommendations: recommend() 결과
            show_details: 상세 정보 표시 여부
        """
        if not recommendations:
            print("\n추천할 카드가 없습니다.")
            return
        
        print(f"\n{'='*70}")
        print(f"✨ 추천 카드 Top {len(recommendations)}")
        print(f"{'='*70}\n")
        
        if show_details:
            print(f"{'순위':<4} {'카드명':<30} {'점수':>6} {'채택률':>7} {'평균':>5}")
            print("-" * 70)
            
            for i, (card, score, detail) in enumerate(recommendations, 1):
                print(f"{i:<4} {card:<30} {score:>6.3f} "
                      f"{detail['adoption_rate']:>6.1f}% "
                      f"{detail['avg_count']:>5.1f}장")
        else:
            for i, (card, score, _) in enumerate(recommendations, 1):
                print(f"  {i:2d}. {card:<30} (점수: {score:.3f})")
    
    
    # ========================================
    # 덱 완성도 계산
    # ========================================
    def calculate_deck_completion(
        self,
        user_cards: Set[str],
        target_archetype: str
    ) -> Dict[str, float]:
        """
        현재 덱 완성도 계산
        
        Args:
            user_cards: 사용자 보유 카드
            target_archetype: 목표 아키타입
        
        Returns:
            완성도 정보 딕셔너리
        """
        archetype_decks = self.parser.get_archetype_decks(target_archetype)
        
        if not archetype_decks:
            return {'error': f"'{target_archetype}' 아키타입을 찾을 수 없습니다."}
        
        # 대표 덱 선택 (1위 덱 또는 평균)
        reference_deck = archetype_decks[0]  # 순위 높은 덱
        reference_cards = reference_deck['cards']
        
        # 완성도 계산
        owned_in_deck = user_cards.intersection(reference_cards)
        completion_rate = len(owned_in_deck) / len(reference_cards) if reference_cards else 0
        
        # 필수 카드 완성도
        essential_cards = self.parser.get_essential_cards(target_archetype, threshold=70)
        owned_essential = user_cards.intersection(essential_cards)
        essential_completion = len(owned_essential) / len(essential_cards) if essential_cards else 0
        
        return {
            'completion_rate': completion_rate,
            'essential_completion': essential_completion,
            'owned_cards': len(owned_in_deck),
            'total_cards': len(reference_cards),
            'owned_essential': len(owned_essential),
            'total_essential': len(essential_cards),
            'missing_essential': essential_cards - user_cards
        }


# ========================================
# 사용 예시
# ========================================
def main():
    """실제 사용 예시 - 자동 추론 포함"""
    
    print("="*70)
    print("TCG Card Recommendation System")
    print("Deck Completion Recommender with Auto-Detection")
    print("="*70)
    
    # 1. 추천 시스템 초기화
    recommender = DeckCompletionRecommender('final_merged_dataset.json')
    
    # ========================================
    # 시나리오 A: 자동 아키타입 추론 모드
    # ========================================
    print(f"\n{'='*70}")
    print(f"🤖 시나리오 A: 자동 아키타입 추론 모드")
    print(f"{'='*70}")
    print("→ 초보자가 아키타입을 모르는 상황을 시뮬레이션")
    
    user_collection_auto = {
        'Charmander',
        'Charmeleon',
        'pdgeot',
        'Pidgeotto',
        'Pidgeot ex',
        'Fire Energy',
        'Buddy-Buddy Poffin',
        'Fezandipiti ex',
        'Boss\'s Orders',
        'Ultra Ball',
        'Arven',
        'Rare Candy',
        'Super Rod',
        'Iono',
    }
    
    print(f"\n📦 사용자 보유 카드: {len(user_collection_auto)}종류")
    for card in sorted(user_collection_auto):
        print(f"  • {card}")
    
    # 자동 추론 + 추천
    print(f"\n{'─'*70}")
    print("🔍 아키타입 자동 추론 중...")
    print(f"{'─'*70}")
    
    recommendations_auto = recommender.recommend(
        user_cards=user_collection_auto,
        target_archetype=None,  # 🔥 자동 추론!
        top_k=10
    )
    
    # 추론된 아키타입 확인
    detected_archetype, similarity = recommender.auto_detect_archetype(user_collection_auto)
    
    # 완성도 확인
    completion_auto = recommender.calculate_deck_completion(
        user_collection_auto,
        detected_archetype
    )
    
    print(f"\n{'='*70}")
    print(f"📊 [자동 모드] 현재 덱 완성도")
    print(f"{'='*70}")
    print(f"추론된 아키타입: {detected_archetype} (유사도: {similarity:.1%})")
    print(f"전체 완성도: {completion_auto['completion_rate']:.1%}")
    print(f"필수 카드 완성도: {completion_auto['essential_completion']:.1%}")
    
    # 추천 결과 출력
    recommender.print_recommendations(recommendations_auto, show_details=True)
    
    # 추천 후 예상 완성도
    if recommendations_auto:
        recommended_cards_auto = {card for card, _, _ in recommendations_auto}
        updated_collection_auto = user_collection_auto.union(recommended_cards_auto)
        
        updated_completion_auto = recommender.calculate_deck_completion(
            updated_collection_auto,
            detected_archetype
        )
        
        print(f"\n{'='*70}")
        print(f"📈 [자동 모드] 추천 카드 구매 시 예상 완성도")
        print(f"{'='*70}")
        print(f"전체 완성도: {completion_auto['completion_rate']:.1%} → "
              f"{updated_completion_auto['completion_rate']:.1%} "
              f"(+{(updated_completion_auto['completion_rate'] - completion_auto['completion_rate']):.1%})")
        print(f"필수 카드: {completion_auto['essential_completion']:.1%} → "
              f"{updated_completion_auto['essential_completion']:.1%} "
              f"(+{(updated_completion_auto['essential_completion'] - completion_auto['essential_completion']):.1%})")
    
    



if __name__ == "__main__":
    main()

