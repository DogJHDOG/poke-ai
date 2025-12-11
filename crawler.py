from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
import json
import os
import time

def setup_driver(headless=True):
    """
    Chrome 드라이버 설정
    """
    chrome_options = Options()
    if headless:
        chrome_options.add_argument('--headless')
    
    chrome_options.page_load_strategy = 'eager'
    chrome_options.add_argument('--no-sandbox')
    chrome_options.add_argument('--disable-dev-shm-usage')
    chrome_options.add_argument('--disable-gpu')
    chrome_options.add_argument('--window-size=1920,1080')
    chrome_options.add_argument('user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')
    chrome_options.add_argument("--log-level=3")
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    
    driver.set_page_load_timeout(30)
    driver.set_script_timeout(30)
    
    return driver

def crawl_deck_by_id(deck_id, driver):
    """
    특정 덱 ID 페이지(decks/list/{id})에 접속하여 정보 크롤링
    """
    url = f"https://limitlesstcg.com/decks/list/{deck_id}"
    print(f" >> [ID: {deck_id}] 접속 중: {url}")
    
    try:
        driver.get(url)
        
        # 덱 리스트가 뜰 때까지 대기
        wait = WebDriverWait(driver, 10)
        wait.until(EC.presence_of_element_located((By.CLASS_NAME, "decklist-card")))
        
        # 1. 메타 데이터 수집 (제목, 플레이어, 대회 정보 등)
        # 페이지 상단의 제목 부분에서 정보를 유추합니다.
        metadata = {
            "id": deck_id,
            "url": url,
            "deck_name": "Unknown",
            "player": "Unknown",
            "event": "Unknown",
            "format": "Unknown"
        }
        
        try:
            # 덱 이름 추출 시도 (보통 h1이나 title 태그)
            page_title = driver.title  # 예: "PlayerName's DeckName - EventName"
            if " - " in page_title:
                parts = page_title.split(" - ")
                metadata['deck_name'] = parts[0].strip() # Player's DeckName
                if len(parts) > 1:
                    metadata['event'] = parts[1].strip()
            
            # 페이지 내의 특정 요소에서 더 정확한 정보 추출 시도
            try:
                info_header = driver.find_element(By.CLASS_NAME, "infobox-heading") # 구조에 따라 클래스명 다를 수 있음
                metadata['deck_name'] = info_header.text.strip()
            except:
                pass
                
        except Exception as e:
            print(f"    ⚠️ 메타 데이터 추출 일부 실패: {e}")

        # 2. 카드 리스트 수집
        deck_info = {'pokemon': [], 'trainers': [], 'energy': []}
        columns = driver.find_elements(By.CLASS_NAME, "decklist-column")
        
        for col in columns:
            try:
                heading_el = col.find_element(By.CLASS_NAME, "decklist-column-heading")
                heading = heading_el.get_attribute("textContent").strip()
                
                target_list = None
                if "Pokémon" in heading or "Pokemon" in heading:
                    target_list = deck_info['pokemon']
                elif "Trainer" in heading:
                    target_list = deck_info['trainers']
                elif "Energy" in heading:
                    target_list = deck_info['energy']
                
                if target_list is not None:
                    cards = col.find_elements(By.CLASS_NAME, "decklist-card")
                    for card in cards:
                        try:
                            name_el = card.find_element(By.CLASS_NAME, "card-name")
                            count_el = card.find_element(By.CLASS_NAME, "card-count")
                            
                            name = name_el.get_attribute("textContent").strip()
                            count = count_el.get_attribute("textContent").strip()
                            
                            # 세트 정보나 카드 번호가 있다면 링크에서 추출 가능 (필요 시 추가)
                            
                            target_list.append({'name': name, 'count': count})
                        except:
                            continue
            except:
                continue
        
        # 최종 결과 병합
        result = {**metadata, 'cards': deck_info}
        return result

    except Exception as e:
        print(f"    ❌ 크롤링 실패: {e}")
        return None

if __name__ == "__main__":
    print("=" * 70)
    print("Limitless TCG 개별 덱 리스트 크롤러")
    print("=" * 70)
    
    # 크롤링할 덱 ID 리스트
    target_deck_ids = [
        22584, 22593, 22604, 22574, 22580, 
        22011, 22014, 22034, 22037, 22040, 
        22047, 22061, 22069
    ]
    
    save_dir = "deck_details"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        
    headless = True
    driver = setup_driver(headless)
    
    success_count = 0
    fail_count = 0
    
    print(f"총 {len(target_deck_ids)}개의 덱 정보를 수집합니다.")
    print("-" * 70)

    try:
        for deck_id in target_deck_ids:
            data = crawl_deck_by_id(deck_id, driver)
            
            if data:
                # 파일 저장
                filename = os.path.join(save_dir, f"deck_{deck_id}.json")
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                print(f"    ✅ 저장 완료: {filename}")
                success_count += 1
            else:
                fail_count += 1
            
            # 서버 부하 방지를 위한 대기
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n!!! 사용자 중단 !!!")
        
    finally:
        driver.quit()

    print("\n" + "=" * 70)
    print("작업 종료")
    print(f"성공: {success_count}, 실패: {fail_count}")
    print(f"저장 폴더: ./{save_dir}/")
    print("=" * 70)