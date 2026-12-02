"""실행: python -m streamlit run app.py"""
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import streamlit as st
import agent

def secret(name, default=''):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

st.set_page_config(page_title='우리 어디서 볼까?', page_icon='🚉', layout='wide')
st.title('우리 어디서 볼까?')
st.caption('출발역은 이동 기준으로 비교하고, 선정 역의 활동은 ChromaDB와 웹에서 찾습니다.')

with st.sidebar:
    st.header('연결 설정')
    key = st.text_input('OpenAI API 키', type='password', value=secret('OPENAI_API_KEY', os.getenv('OPENAI_API_KEY', '')))
    model = st.text_input('모델', value=secret('OPENAI_MODEL', os.getenv('OPENAI_MODEL', agent.MODEL)))
    base_url = st.text_input('API 주소 (외부 발급 키에 필요한 경우)', value=secret('OPENAI_BASE_URL', os.getenv('OPENAI_BASE_URL', '')))
    st.caption('일반 OpenAI 키는 API 주소를 비워두세요. 외부 발급 키는 발급처의 /v1 주소와 모델 지원을 확인하세요.')
    st.caption('키는 서버 파일·ChromaDB에 저장하지 않습니다. 웹 검색에는 발급처의 권한과 지원이 필요합니다.')
    with st.expander('지원 역 보기'):
        st.write(', '.join(agent.STATIONS))
    st.caption(f'지원 데이터: {len(agent.STATIONS)}개 역. 수도권 전체 노선을 모두 포함하지는 않습니다.')

text = st.text_area('어디서 출발하고, 무엇을 하고 싶나요?',
    '서울대입구역, 수원역에서 출발하는 두 명이 친구 모임을 하려고 해. 60분 이내로 이동하고 식당이랑 카페에 가고 싶어. 예산은 2만 원이야.', height=130)
with st.expander('시간 조건 직접 설정 (선택)'):
    use_limit = st.checkbox('최대 이동시간 직접 지정')
    limit = st.number_input('최대 이동시간(분)', 1, 300, 60)
    use_deadline = st.checkbox('출발 시각과 도착 희망 시각으로 제한시간 계산')
    now = datetime.now(ZoneInfo('Asia/Seoul'))
    a, b = st.columns(2)
    with a:
        depart_date = st.date_input('출발 날짜', now.date())
        depart_time = st.time_input('출발 시각 (한국)', now.time().replace(second=0, microsecond=0))
    with b:
        arrive_date = st.date_input('도착 날짜', now.date())
        arrive_time = st.time_input('도착 희망 시각 (한국)')
    st.caption('문장에 도착 시각만 쓰면 출발 시각이 없으므로 정시 도착 여부를 확정할 수 없습니다.')

if st.button('만남 장소 추천', type='primary'):
    try:
        max_minutes = int(limit) if use_limit else None
        if use_deadline:
            minutes = int((datetime.combine(arrive_date, arrive_time)-datetime.combine(depart_date, depart_time)).total_seconds()/60)
            if minutes <= 0:
                raise ValueError('도착 시각은 출발 시각보다 뒤여야 합니다.')
            max_minutes = min(minutes, max_minutes) if max_minutes is not None else minutes
        with st.spinner('이동 비교 → Chroma 검색 → 웹 검색 및 근거 확인 중…'):
            knowledge = agent.Knowledge()
            result = agent.run_agent(text, knowledge, key, model, base_url.strip() or None, max_minutes)
        st.session_state['result'] = result
    except ValueError as exc:
        st.error(str(exc))
        st.session_state.pop('result', None)
    except Exception:
        st.error('실행하지 못했습니다. requirements.txt 설치 여부, data 폴더와 ChromaDB 폴더의 쓰기 권한을 확인하세요.')
        st.session_state.pop('result', None)

if 'result' in st.session_state:
    r = st.session_state['result']
    req = r['request']
    st.subheader('파악한 조건')
    st.json(req)
    if req.get('arrival_time') and not use_deadline:
        st.info('문장에서 도착 시각을 파악했습니다. 정시 도착 조건은 출발 시각과 함께 위에서 지정하세요.')
    st.warning('이동시간은 실시간 길찾기 결과가 아닙니다. 노선 그래프에 공개 구간값·추정값과 환승 5분 가정이 섞여 있으며 대기·급행을 반영하지 않습니다. 직접 조사값은 출처와 확인일을 별도 표시합니다.')
    if r['status'] == 'no_feasible':
        st.info('현재 이동시간 자료에서 제한시간을 만족하는 역이 없습니다. 가까운 대안을 아래에서 비교하세요.')
    else:
        st.subheader(r['meeting']['station']+'역에서 만나요')
        st.write(f"예상 최장 이동 {r['meeting']['max']}분 · 참여자 간 편차 {r['meeting']['gap']}분")
        st.table([dict(참여자=i+1, 출발역=o, 이동시간_분=leg['minutes'], 환승횟수=leg['transfers'],
                       데이터=leg['basis'], 출처=leg['source'])
                  for i, (o, leg) in enumerate(zip(req['origins'], r['meeting']['legs']))])
        st.subheader('이렇게 함께해요')
        st.write(r['plan'])
        if req['budget'] is not None:
            st.caption(f"1인 예산 {req['budget']:,}원. 저장 목록에는 확인된 가격이 없어 예산 충족을 확정하지 않습니다.")
        st.subheader('웹에서 찾은 장소·운영 참고 정보')
        st.write(r['web']['text'])
        for source in r['web']['sources']:
            st.link_button(source['title'][:100], source['url'])
        with st.expander('내가 정리한 장소 · 영업 여부 미확인'):
            st.caption('이 목록은 만남 역 순위에 사용하지 않습니다. 웹 조사 결과에서 폐업 여부를 확인하세요.')
            for category, places in r['saved'].items():
                st.write(category+': '+(', '.join(p['name'] for p in places) or '저장된 목록 없음'))
        with st.expander('기준 역에서 1~2역 이내 대안'):
            st.caption('이동 조건을 만족하는 역만 표시합니다. 활동 정보로 기준 역을 자동 변경하지 않습니다.')
            st.table([{'역': x['station'], '기준역과_간격': x['stops'], '최장_분': x['max'], '편차_분': x['gap']}
                      for x in r['alternatives']])
    with st.expander('상위 후보 비교'):
        st.table([{'역': x['station'], '최장_분': x['max'], '편차_분': x['gap'], '평균_분': x['mean'], '시간조건': x['feasible']}
                  for x in r['ranking']])
    with st.expander('Agent 처리 과정'):
        st.json(r['trace'])
    st.download_button('이번 결과 JSON 내려받기', json.dumps(r, ensure_ascii=False, indent=2), 'meeting_result.json', 'application/json')
