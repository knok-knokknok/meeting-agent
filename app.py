"""실행: python -m streamlit run app.py"""
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import streamlit as st
try:
    import agent
except FileNotFoundError as exc:
    if os.path.basename(exc.filename or '') != 'network.json':
        raise
    st.error('노선 파일 data/network.json이 필요합니다. 원래 프로젝트의 data 폴더를 app.py와 같은 위치에 두세요.')
    st.stop()

def secret(name, default=''):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

st.set_page_config(page_title='우리 어디서 볼까?', page_icon='🚉', layout='wide')
st.title('우리 어디서 볼까?')
st.caption('출발역은 이동시간으로 비교하고, 만남 역 주변의 장소는 저장한 지역별 장소 데이터에서 찾습니다.')

# 인증 정보는 서버에서만 읽고 입력창·결과·다운로드에 포함하지 않는다.
key = str(secret('OPENAI_API_KEY', os.getenv('OPENAI_API_KEY', '')) or '').strip()
model = str(secret('OPENAI_MODEL', agent.MODEL))
base_url = str(secret('OPENAI_BASE_URL', os.getenv('OPENAI_BASE_URL', '')) or '').strip()
naver_provider = str(secret('NAVER_SEARCH_PROVIDER', os.getenv('NAVER_SEARCH_PROVIDER', 'hub')))
naver_id = str(secret('NAVER_CLIENT_ID', os.getenv('NAVER_CLIENT_ID', '')) or '').strip()
naver_secret = str(secret('NAVER_CLIENT_SECRET', os.getenv('NAVER_CLIENT_SECRET', '')) or '').strip()

@st.cache_resource
def load_knowledge(source_mtime):
    return agent.Knowledge()
with st.sidebar:
    st.header('이용 안내')
    st.caption('자연어 조건을 파악한 뒤 비슷한 이동시간과 짧은 평균시간을 함께 비교합니다.')
    st.caption('지역 활동은 저장 목록에서 찾습니다. 서버에 네이버 검색이 연결되어 있으면 검색 결과도 함께 표시합니다.')
    st.caption(f'지원 범위: {len(agent.STATIONS)}개 역. 수도권 전체 노선을 모두 포함하지는 않습니다.')
    if not key or not model:
        st.caption('현재는 규칙 기반 입력 해석으로 실행됩니다.')
    with st.expander('지원 역 보기'):
        st.write(', '.join(agent.STATIONS))

text = st.text_area('어디서 출발하고, 무엇을 하고 싶나요?',
    '서울대입구역, 수원역에서 출발하는 두 명이 친구 모임을 하려고 해. 60분 이내로 이동하고 식당이랑 카페에 가고 싶어.', height=130)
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
        with st.spinner('이동시간과 주변 장소를 조회하고 있습니다…'):
            knowledge = load_knowledge((agent.ROOT/'data/places_source.csv').stat().st_mtime_ns)
            result = agent.run_agent(text, knowledge, key, model, base_url or None, max_minutes,
                                     naver_client_id=naver_id, naver_client_secret=naver_secret,
                                     naver_provider=naver_provider)
        st.session_state['result'] = result
    except FileNotFoundError as exc:
        st.error(f'프로젝트에 필요한 파일을 찾을 수 없습니다 ({os.path.basename(exc.filename or "")}). data 폴더를 확인하세요.')
        st.session_state.pop('result', None)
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
        st.subheader(agent.station_label(r['meeting']['station'])+'에서 만나요')
        st.write(f"예상 평균 이동 {r['meeting']['mean']}분 · 최장 이동 {r['meeting']['max']}분 · 참여자 간 편차 {r['meeting']['gap']}분")
        st.table([dict(참여자=i+1, 출발역=o, 이동시간_분=leg['minutes'], 환승횟수=leg['transfers'],
                       데이터=leg['basis'], 출처=leg['source'])
                  for i, (o, leg) in enumerate(zip(req['origins'], r['meeting']['legs']))])
        st.subheader('이렇게 함께해요')
        st.write(r['plan'])
        if req['budget'] is not None:
            st.caption(f"1인 예산 {req['budget']:,}원. 저장 목록에는 확인된 가격이 없어 예산 충족을 확정하지 않습니다.")
        st.caption('시간 차이 15분 이내를 우선 비교합니다. 해당 후보가 없으면 최소 편차+5분으로 넓힙니다. 점수=평균시간+0.2×편차−만남 거점 보정(3분). 거점 목록은 편집 기준이며 인기도 통계가 아닙니다.')
        st.subheader('이 역에서 해볼 만한 활동 3곳')
        st.caption('첨부 조사 목록의 장소입니다. 상세 업종과 확인 상태를 함께 보세요. 역에서 장소까지의 도보·버스 시간은 위 이동시간에 포함되지 않습니다.')
        if not r['activities']:
            st.info('이 역의 활동 장소 자료가 아직 부족합니다.')
        for p in r['activities']:
            st.markdown('**'+p['name']+'**')
            st.write(p.get('feature', ''))
            blog=p.get('blog',{})
            for post in blog.get('posts',[]):
                st.write(post.get('summary') or post.get('title',''))
                st.caption((post.get('blogger') or '네이버 블로그')+' · '+post.get('date',''))
                if post.get('url'): st.link_button('블로그 후기 보기',post['url'])
            if blog.get('status')=='database_fallback': st.caption('검색 한도 초과 또는 실패로 저장 DB에서 추천했습니다.')
            st.caption(p['category']+' · '+p['verification_status'])
            blog=p.get('blog',{})
            for post in blog.get('posts',[]):
                st.write(post.get('summary') or post.get('title',''))
                st.caption((post.get('blogger') or '네이버 블로그')+' · '+post.get('date',''))
                if post.get('url'):
                    st.link_button('블로그 후기 보기',post['url'])
            if blog.get('status')=='database_fallback':
                st.caption('네이버 검색 한도 초과 또는 검색 실패로 저장된 장소 데이터에서 추천했습니다.')
            st.link_button('주변의 비슷한 장소 찾기', 'https://search.naver.com/search.naver?'+agent.urlencode({'query':agent.station_label(p['station'])+' '+p['category']}))
            st.caption('출처 조회일: '+p.get('checked_at', '미확인')+' · 현재 운영 여부는 방문 전 확인')
            if p.get('source_url'):
                st.link_button('자료 출처 보기', p['source_url'])
        if r['place_count'] < 3:
            st.info(f"이 역의 저장 장소는 {r['place_count']}개로, 목표인 3개에 아직 못 미칩니다.")
        st.subheader('식당·카페 등 저장된 추천 장소')
        st.caption('사용자 목록과 후기 참고 자료. 가격·영업 상태는 방문 전 확인하세요.')
        for category, places in r['saved'].items():
            st.markdown('**'+category+'**')
            if not places:
                st.caption('이 역에는 해당 유형의 저장 자료가 없습니다. 아래 주변 역 대안이나 직접 검색을 이용하세요.')
            for p in places:
                st.write(p['name']+' — '+p.get('feature', ''))
                st.caption(p.get('reference_method', '')+' · 자료 조회일 '+p.get('checked_at', '미확인'))
                if p.get('review_url'):
                    st.link_button('네이버 블로그 원문', p['review_url'])
                if p.get('source_url'):
                    st.link_button('확인한 참고 자료', p['source_url'])
        naver=r['naver']
        with st.expander('네이버 블로그 추가 검색', expanded=naver['status'] != 'unavailable'):
            if naver.get('message'):
                st.info('저장된 장소 추천은 계속 이용할 수 있습니다. '+naver['message'])
            for group in naver.get('groups',[]):
                st.write(group['query'])
                if group.get('places'):
                    st.dataframe([{'장소명':p['name'],'업종':p['category'],'주소':p['address'],'업체 링크':p['url']} for p in group['places']],hide_index=True,
                        column_config={'업체 링크':st.column_config.LinkColumn()})
                elif 'places' in group:
                    st.caption('해당 검색 결과가 없습니다.')
                if group.get('error'):
                    st.caption(group['error'])
                st.link_button('네이버에서 직접 검색',group['search_url'])
            st.caption('네이버 지역 검색 결과에도 메뉴 가격은 포함되지 않습니다. 방문 전 영업·가격·위치를 확인하세요.')
        with st.expander('기준 역에서 1~2역 이내 대안'):
            st.caption('이동 조건을 만족하는 역만 표시합니다. 활동 정보로 기준 역을 자동 변경하지 않습니다.')
            st.table([{'역': x['station'], '기준역과_간격': x['stops'], '최장_분': x['max'], '편차_분': x['gap']}
                      for x in r['alternatives']])
    with st.expander('상위 후보 비교'):
        st.table([{'역': x['station'], '최장_분': x['max'], '편차_분': x['gap'], '평균_분': x['mean'], '만남거점':x['meeting_hub'], '종합점수':x['score'], '시간조건': x['feasible']}
                  for x in r['ranking']])
    with st.expander('Agent 처리 과정'):
        st.json(r['trace'])
    st.download_button('이번 결과 JSON 내려받기', json.dumps(r, ensure_ascii=False, indent=2), 'meeting_result.json', 'application/json')
