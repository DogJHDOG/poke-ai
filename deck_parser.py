"""
TCG Deck Parser
Tournament JSON 데이터를 구조화된 형태로 파싱
"""

import json
import pandas as pd
from typing import Dict, List, Set, Tuple
from collections import defaultdict, Counter


class DeckParser:
    """덱 데이터 파싱 및 분석 클래스"""
    
    def __init__(self, json_file_path: str):
        """
        Args:
            json_file_path: tournament JSON 파일 경로
        """
        with open(json_file_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        
        self.decks = []  # 파싱된 덱 리스트
        self.all_cards = set()  # 전체 카드 목록
        
    
    def parse_all_decks(self) -> List[Dict]:
        """
        모든 덱을 파싱하여 구조화된 형태로 변환
        
        Returns:
            파싱된 덱 리스트
        """
        self.decks = []
        
        for entry in self.raw_data:
            # cards 정보가 없으면 스킵
            if not entry.get('cards'):
                continue
            
            parsed_deck = self._parse_single_deck(entry)
            self.decks.append(parsed_deck)
        
        print(f"✅ 총 {len(self.decks)}개 덱 파싱 완료")
        return self.decks
        
    def _parse_single_deck(self, entry: Dict) -> Dict:
        """
        단일 덱 데이터 파싱
        
        Args:
            entry: JSON의 각 덱 정보
        
        Returns:
            파싱된 덱 정보
        """
        cards_data = entry['cards']
        
        # 카드 리스트 추출
        all_cards = []
        card_counts = {}
        
        # Pokemon 카드
        for pokemon in cards_data.get('pokemon', []):
            card_name = self._normalize_card_name(pokemon['name'])
            card_count = int(pokemon['count'])
            all_cards.append(card_name)
            card_counts[card_name] = card_count
            self.all_cards.add(card_name)
        
        # Trainer 카드
        for trainer in cards_data.get('trainers', []):
            card_name = self._normalize_card_name(trainer['name'])
            card_count = int(trainer['count'])
            all_cards.append(card_name)
            card_counts[card_name] = card_count
            self.all_cards.add(card_name)
        
        # Energy 카드
        for energy in cards_data.get('energy', []):
            card_name = self._normalize_card_name(energy['name'])
            card_count = int(energy['count'])
            all_cards.append(card_name)
            card_counts[card_name] = card_count
            self.all_cards.add(card_name)
        
        # ============================================================
        # 🔥 수정: rank 필드 안전하게 처리
        # ============================================================
        rank_value = entry.get('rank')  # KeyError 방지
        
        # rank가 있으면 int로 변환, 없거나 빈 문자열이면 None
        if rank_value is not None and rank_value != '':
            try:
                rank = int(rank_value)
            except (ValueError, TypeError):
                rank = None
        else:
            rank = None
        
        # 덱 정보 구조화
        parsed_deck = {
            'rank': rank,  # 🔥 수정된 부분
            'player': entry.get('player', 'Unknown'),  # 안전하게 처리
            'country': entry.get('country', 'Unknown'),
            'archetype': entry.get('deck_name', 'Unknown'),
            'list_url': entry.get('list_url', ''),
            'cards': set(all_cards),  # 중복 제거된 카드 세트
            'card_counts': card_counts,  # 카드별 장수
            'total_cards': sum(card_counts.values()),  # 총 카드 수
            'unique_cards': len(card_counts)  # 고유 카드 종류
        }
        
        return parsed_deck
    
    def _normalize_card_name(self, name: str) -> str:
        """
        카드명 정규화 (공백, 대소문자 처리)
        
        Args:
            name: 원본 카드명
        
        Returns:
            정규화된 카드명
        """
        # 앞뒤 공백 제거
        normalized = name.strip()
        
        # 연속된 공백을 하나로
        normalized = ' '.join(normalized.split())
        
        return normalized
    
    
    def get_archetype_decks(self, archetype: str) -> List[Dict]:
        """
        특정 아키타입의 덱들만 필터링
        
        Args:
            archetype: 덱 아키타입 (예: "Gardevoir Jellicent")
        
        Returns:
            해당 아키타입 덱 리스트
        """
        return [deck for deck in self.decks if deck['archetype'] == archetype]
    
    
    def get_top_n_decks(self, n: int = 8) -> List[Dict]:
        """
        상위 N개 덱만 가져오기
        
        Args:
            n: 상위 몇 개
        
        Returns:
            상위 N개 덱
        """
        # rank가 있는 덱만 필터링하고 정렬
        ranked_decks = [d for d in self.decks if d['rank'] is not None]
        ranked_decks.sort(key=lambda x: x['rank'])
        
        return ranked_decks[:n]
    
    
    def analyze_archetype(self, archetype: str, min_decks: int = 2) -> Dict:
        """
        특정 아키타입의 카드 채택률 분석
        
        Args:
            archetype: 분석할 아키타입
            min_decks: 최소 덱 개수 (이보다 적으면 분석 안 함)
        
        Returns:
            카드별 채택률 정보
        """
        archetype_decks = self.get_archetype_decks(archetype)
        
        if len(archetype_decks) < min_decks:
            print(f"⚠️  '{archetype}' 덱이 {len(archetype_decks)}개뿐입니다. (최소 {min_decks}개 필요)")
            return {}
        
        total_decks = len(archetype_decks)
        card_appearances = Counter()  # 카드가 등장한 덱 수
        card_total_counts = Counter()  # 카드 총 투입 장수
        
        # 각 덱 순회하며 카드 정보 수집
        for deck in archetype_decks:
            for card, count in deck['card_counts'].items():
                card_appearances[card] += 1
                card_total_counts[card] += count
        
        # 채택률 계산
        card_analysis = {}
        for card in card_appearances:
            adoption_rate = (card_appearances[card] / total_decks) * 100
            avg_count = card_total_counts[card] / card_appearances[card]
            
            card_analysis[card] = {
                'adoption_rate': round(adoption_rate, 1),  # 채택률 (%)
                'appearances': card_appearances[card],  # 등장 덱 수
                'avg_count': round(avg_count, 2),  # 평균 투입 장수
                'total_count': card_total_counts[card]  # 총 투입 장수
            }
        
        # 채택률 높은 순으로 정렬
        card_analysis = dict(sorted(
            card_analysis.items(),
            key=lambda x: x[1]['adoption_rate'],
            reverse=True
        ))
        
        print(f"\n{'='*70}")
        print(f"🎯 '{archetype}' 아키타입 분석 (덱 수: {total_decks}개)")
        print(f"{'='*70}")
        
        return card_analysis
    
    
    def get_essential_cards(
        self,
        archetype: str,
        threshold: int = 70
    ) -> Set[str]:
        """
        필수 카드 추출 (채택률 threshold 이상)
        
        Args:
            archetype: 아키타입명
            threshold: 필수 카드 기준 채택률 (%)
        
        Returns:
            필수 카드 세트
        """
        card_analysis = self.analyze_archetype(archetype)
        
        essential_cards = {
            card for card, stats in card_analysis.items()
            if stats['adoption_rate'] >= threshold
        }
        
        return essential_cards
    
    
    def print_deck_summary(self, deck: Dict):
        """덱 요약 정보 출력"""
        print(f"\n{'='*60}")
        print(f"🏆 {deck['rank']}위: {deck['player']} ({deck['country']})")
        print(f"📦 덱: {deck['archetype']}")
        print(f"🔗 URL: {deck['list_url']}")
        print(f"📊 총 {deck['total_cards']}장 / {deck['unique_cards']}종류")
        print(f"{'='*60}")
    
    
    def print_card_analysis(
        self,
        card_analysis: Dict,
        top_n: int = 20,
        show_all: bool = False
    ):
        """
        카드 분석 결과 출력
        
        Args:
            card_analysis: analyze_archetype()의 결과
            top_n: 출력할 카드 개수
            show_all: 모든 카드 출력 여부
        """
        if not card_analysis:
            print("분석 결과가 없습니다.")
            return
        
        print(f"\n{'카드명':<30} {'채택률':>8} {'등장':>6} {'평균':>6}")
        print("-" * 60)
        
        items = list(card_analysis.items())
        display_items = items if show_all else items[:top_n]
        
        for card, stats in display_items:
            print(f"{card:<30} {stats['adoption_rate']:>7.1f}% "
                  f"{stats['appearances']:>6}개 "
                  f"{stats['avg_count']:>6.1f}장")
        
        if not show_all and len(items) > top_n:
            print(f"\n... 외 {len(items) - top_n}개 카드")
    
    
    def export_to_csv(self, output_file: str):
        """
        파싱된 덱 정보를 CSV로 저장
        
        Args:
            output_file: 출력 파일명
        """
        if not self.decks:
            print("⚠️  파싱된 덱이 없습니다. parse_all_decks()를 먼저 실행하세요.")
            return
        
        # DataFrame 변환용 데이터
        rows = []
        for deck in self.decks:
            row = {
                'rank': deck['rank'],
                'player': deck['player'],
                'country': deck['country'],
                'archetype': deck['archetype'],
                'total_cards': deck['total_cards'],
                'unique_cards': deck['unique_cards'],
                'cards': ', '.join(sorted(deck['cards'])),
                'list_url': deck['list_url']
            }
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"✅ CSV 저장 완료: {output_file}")
    
    
    def get_archetype_list(self) -> List[Tuple[str, int]]:
        """
        모든 아키타입과 덱 개수 반환
        
        Returns:
            (아키타입명, 덱 개수) 튜플 리스트
        """
        archetype_counts = Counter(deck['archetype'] for deck in self.decks)
        return archetype_counts.most_common()


def main():
    """실제 사용 예시"""
    
    print("="*70)
    print("TCG Deck Parser - Tournament Data Analysis")
    print("="*70)
    
    # 1. 파서 초기화
    parser = DeckParser('tournament_546_detailed_20251209_162707.json')
    
    # 2. 모든 덱 파싱
    decks = parser.parse_all_decks()
    
    # 3. 아키타입 목록 확인
    print("\n📋 덱 아키타입 목록:")
    print("-" * 60)
    for archetype, count in parser.get_archetype_list():
        if archetype:  # 빈 이름 제외
            print(f"  • {archetype:<30} : {count}개")
    
    # 4. 상위 3개 덱 요약
    print("\n" + "="*70)
    print("🏆 Top 3 덱 요약")
    print("="*70)
    top3 = parser.get_top_n_decks(3)
    for deck in top3:
        parser.print_deck_summary(deck)
    
    # 5. 특정 아키타입 분석 (Gardevoir Jellicent)
    archetype = "Charizard"
    card_analysis = parser.analyze_archetype(archetype)
    
    if card_analysis:
        parser.print_card_analysis(card_analysis, top_n=15)
        
        # 필수 카드 추출
        print(f"\n{'='*70}")
        print(f"✨ 필수 카드 (채택률 70% 이상)")
        print(f"{'='*70}")
        essential = parser.get_essential_cards(archetype, threshold=70)
        for i, card in enumerate(sorted(essential), 1):
            rate = card_analysis[card]['adoption_rate']
            print(f"  {i:2d}. {card:<30} ({rate:.1f}%)")
    
    # 6. CSV 저장
    parser.export_to_csv('parsed_decks_analysis.csv')
    
    # 7. 다른 아키타입도 분석
    print("\n" + "="*70)
    print("📊 다른 아키타입 간단 분석")
    print("="*70)
    
    for archetype, count in parser.get_archetype_list()[:5]:
        if archetype and count >= 2:
            print(f"\n🎯 {archetype} ({count}개 덱)")
            analysis = parser.analyze_archetype(archetype)
            if analysis:
                # 상위 5개만 출력
                top5 = list(analysis.items())[:5]
                for card, stats in top5:
                    print(f"   • {card:<25} {stats['adoption_rate']:>6.1f}%")


if __name__ == "__main__":
    main()