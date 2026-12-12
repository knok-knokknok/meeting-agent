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
# Streamlit의 현재 테마 색을 그대로 사용해 밝은/어두운 테마 모두 지원합니다.
st.markdown("""<style>
.block-container {max-width:1200px; padding-top:5rem; padding-bottom:3rem;}
h1 {line-height:1.3 !important; padding-top:0.35rem !important; overflow:visible;}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;}
button[kind="primary"] {background:#5948ed; color:#fff; border:0;}
button[kind="primary"]:hover {background:#4938d5; color:#fff;}
@media (max-width:640px) {
    .block-container {padding-top:5rem;}
    h1 {font-size:2rem !important;}
}
</style>""",unsafe_allow_html=True)
st.title('우리 어디서 볼까?')
st.caption('약속 장소 추천 에이전트')

def setting(name,default=''):
    return str(secret(name,'') or os.getenv(name,default) or '').strip()
@st.cache_resource
def load_knowledge(mtime):
    return agent.Knowledge()
def render_place(place):
    st.markdown('**'+place['name']+'**')
    st.caption(place.get('category',''))
    st.write(place.get('feature',''))
    posts=place.get('blog',{}).get('posts',[])
    if posts:
        st.caption(posts[0].get('summary',''))
        if posts[0].get('url'): st.link_button('블로그 후기',posts[0]['url'])
    web=place.get('web',{})
    if web.get('documents'):
        with st.expander('웹 검색 자료'):
            st.caption('네이버 웹문서 검색의 제목과 요약입니다. 본문·최신 운영 정보는 원문에서 확인하세요.')
            for document in web['documents']:
                st.link_button(document['title'],document['url'])
                st.caption(document.get('summary',''))
    elif web.get('status') not in [None,'skipped','empty']:
        st.caption('웹문서 검색: '+agent.naver_diagnosis(web))
    if place.get('source_url'): st.link_button('장소 출처',place['source_url'])
    if place.get('blog',{}).get('status')=='database_fallback': st.caption('저장 자료 · 현재 영업 및 가격은 확인 필요')

left,right=st.columns([1,1.5],gap='large')
with left:
    with st.container(border=True):
        st.subheader('출발역과 하고 싶은 활동')
        st.caption('출발역 2~4개를 쉼표로 구분 · 신촌·양평은 노선도 입력')
        text=st.text_area('약속 조건', '서울대입구역, 사당역에서 출발해. 20분 이내로 식당과 카페에 가고 싶어.',height=110,label_visibility='collapsed')
        clicked=st.button('추천받기',type='primary',use_container_width=True)
        with st.expander('조건 직접 설정 (선택)'):
            st.caption('선택한 항목은 위 문장보다 우선 적용됩니다.')
            use_origins=st.checkbox('출발역 직접 지정')
            origin_text=st.text_input('출발역 2~4개',placeholder='2호선 신촌역, 사당역',disabled=not use_origins)
            use_activities=st.checkbox('활동 직접 선택')
            activities=st.multiselect('하고 싶은 활동',['식당','카페','쇼핑','놀거리','술집','기타(직접 입력)'],default=['식당','카페'],disabled=not use_activities)
            other_activity=st.text_input('기타 활동',placeholder='예: 볼링, 방탈출',max_chars=60,disabled=not (use_activities and '기타(직접 입력)' in activities))
            use_limit=st.checkbox('최대 이동시간 지정')
            limit=st.number_input('최대 이동시간(분)',1,300,20,disabled=not use_limit)
        with st.expander('네이버 연결 확인'):
            st.caption('인증키는 화면에 표시하지 않습니다. API HUB 키는 서버의 NAVER_SEARCH_PROVIDER를 hub로 설정하세요.')
            if st.button('연결 상태 확인'):
                probe=agent.naver_local_search('강남',['카페'],setting('NAVER_CLIENT_ID'),setting('NAVER_CLIENT_SECRET'),setting('NAVER_SEARCH_PROVIDER','hub'))
                st.info('장소: '+agent.naver_diagnosis(probe))
                if probe['status'] in ['searched','empty']:
                    for label,search in [('블로그',agent.naver_blog_search),('웹문서',agent.naver_web_search)]:
                        checked=search('강남역 카페',setting('NAVER_CLIENT_ID'),setting('NAVER_CLIENT_SECRET'),setting('NAVER_SEARCH_PROVIDER','hub'))
                        st.info(label+': '+agent.naver_diagnosis(checked))
                        if checked['status'] in ['rate_limit','authentication_error']: break
        with st.expander('입력 예시 · 지원 노선'):
            st.markdown('**예시** · 2호선 신촌역, 사당역에서 출발해. 60분 이내로 식당과 카페에 가고 싶어.')
            st.caption('신촌: 2호선 / 경의중앙선 · 양평: 5호선 / 경의중앙선')
            st.caption('구현 범위: 1-9호선, 신분당선, 수인분당선, 경의중앙선, 신림선')
        if clicked:
            # 새 입력 실패 시 이전 추천을 새 결과처럼 보여주지 않습니다.
            for state_key in ('result', 'station_cache', 'submitted_text', 'submitted_limit', 'selected_station', 'submitted_origins', 'submitted_activities'):
                st.session_state.pop(state_key, None)
            try:
                explicit_origins=agent.parse(origin_text+'에서 출발해.')[0]['origins'] if use_origins else None
                explicit_activities=None
                if use_activities:
                    explicit_activities=[c for c in activities if c!='기타(직접 입력)']
                    if '기타(직접 입력)' in activities:
                        if not other_activity.strip():
                            raise agent.InputError('기타 활동을 입력해 주세요. 예: 볼링, 방탈출')
                        explicit_activities.extend(c.strip() for c in other_activity.replace('，',',').split(',') if c.strip())
                    if not explicit_activities:
                        raise agent.InputError('활동을 하나 이상 선택해 주세요.')
                agent.parse(text, origins_override=explicit_origins)
                with st.spinner('이동시간과 장소를 찾고 있어요…'):
                    result=agent.run_agent(text,load_knowledge((agent.ROOT/'data/places_source.csv').stat().st_mtime_ns),
                        setting('OPENAI_API_KEY'),setting('OPENAI_MODEL'),setting('OPENAI_BASE_URL') or None,
                        int(limit) if use_limit else None,naver_client_id=setting('NAVER_CLIENT_ID'),
                        naver_client_secret=setting('NAVER_CLIENT_SECRET'),naver_provider=setting('NAVER_SEARCH_PROVIDER','hub'),
                        explicit_origins=explicit_origins,explicit_activities=explicit_activities)
                    st.session_state['submitted_origins']=explicit_origins
                    st.session_state['submitted_activities']=explicit_activities
                    st.session_state['result']=result
                    st.session_state['station_cache']={result['meeting']['station']:result} if result.get('meeting') else {}
                    st.session_state['submitted_text']=text
                    st.session_state['submitted_limit']=int(limit) if use_limit else None
                    st.session_state.pop('selected_station',None)
            except agent.InputError as exc:
                st.warning(str(exc))
                st.info('입력창을 수정하고 ‘추천받기’를 다시 눌러 주세요. 예시는 아래 ‘입력 예시 · 지원 노선’에서 확인하세요.')
            except Exception:
                st.error('추천을 처리하지 못했습니다. 잠시 후 ‘추천받기’를 다시 눌러 주세요. 문제가 계속되면 ‘네이버 연결 확인’에서 상태를 확인해 주세요.')
        r=st.session_state.get('result')
        if r:
            req=r['request']; st.markdown('**분석한 조건**')
            st.write('📍 출발: '+', '.join(req['origins']))
            st.write('⏱ 최대 이동: '+str(req['max_minutes'])+'분')
            st.write('🎯 목적: '+req['purpose'])
            st.write('☕ 활동: '+', '.join(req['categories']))
            if req.get('budget') is not None: st.caption('예산은 가격 자료가 부족해 참고 정보로만 표시합니다.')
with right:
    if not r:
        st.info('출발역 2~4개와 하고 싶은 활동을 입력하고 ‘추천받기’를 눌러 주세요.')
    elif r['status']=='no_feasible':
        st.info('제한시간을 만족하는 역을 찾지 못했습니다. 시간을 늘려 다시 검색해 주세요.')
    elif r['status'] in ['no_cafe','no_activity']:
        st.info(r.get('message','요청한 활동의 장소를 찾지 못했습니다. 조건을 바꾸어 다시 검색해 주세요.'))
        st.caption(r.get('connection_message',''))
        with st.expander('활동별 검색 기록'):
            st.write(r.get('search_log',[]))
    else:
        choices=r.get('choices', [r['meeting']])
        names=[x['station'] for x in choices]
        current=r['meeting']['station']
        if current not in names: names.insert(0,current)
        selected=st.radio('추천역과 대안',names,index=names.index(current),horizontal=True,
                          format_func=lambda x: agent.station_label(x),key='selected_station')
        if selected != current:
            try:
                with st.spinner('선택한 역의 장소를 찾고 있어요…'):
                    cache=st.session_state.setdefault('station_cache',{})
                    if selected in cache:
                        updated=cache[selected]
                    else:
                        updated=agent.run_agent(st.session_state['submitted_text'],load_knowledge((agent.ROOT/'data/places_source.csv').stat().st_mtime_ns),
                            setting('OPENAI_API_KEY'),setting('OPENAI_MODEL'),setting('OPENAI_BASE_URL') or None,
                            st.session_state['submitted_limit'],naver_client_id=setting('NAVER_CLIENT_ID'),
                            naver_client_secret=setting('NAVER_CLIENT_SECRET'),naver_provider=setting('NAVER_SEARCH_PROVIDER','hub'),selected_station=selected,
                            explicit_origins=st.session_state.get('submitted_origins'),
                            explicit_activities=st.session_state.get('submitted_activities'))
                    if updated.get('status')=='ok' and updated['meeting']['station']==selected:
                        updated['choices']=choices
                        cache[selected]=updated
                        r=updated
                        st.session_state['result']=r
                        req=r['request']
                    else:
                        st.warning('선택한 역의 활동 검색을 완료하지 못해 이전 결과를 유지합니다. 다시 추천받기를 눌러 갱신하세요.')
            except Exception:
                st.error('선택한 역 정보를 불러오지 못했습니다. 다시 시도해 주세요.')
        meeting=r['meeting'];st.success(agent.station_label(meeting['station'])+'에서 만나요!')
        if r.get('mode')=='naver_search':
            st.caption('기준 역과 2역 이내 주변 역 중 요청한 활동 모두에 네이버 검색 결과가 있는 역입니다.')
        else:
            st.warning(r.get('connection_message','네이버 연결 설정을 확인해 주세요.'))
            st.caption('현재 결과는 저장 DB를 사용한 대체 추천입니다.')
        st.caption(f"평균 {meeting['mean']}분 · 최대 {meeting['max']}분 · 시간 차이 {meeting['gap']}분")
        with st.container(border=True):
            st.subheader('참여자별 이동 시간')
            for origin,leg in zip(req['origins'],meeting['legs']):
                st.write(f"{origin} → {meeting['station']} · 약 {leg['minutes']}분 · 환승 {leg['transfers']}회")
            st.caption('이동시간은 추정치이며 대기·급행 및 역에서 장소까지의 이동은 포함하지 않습니다.')
        with st.container(border=True):
            st.subheader('추천 장소')
            st.caption('활동별로 중복을 제외하고 최대 3곳씩 비교해 보세요. 자료가 적으면 찾은 만큼 표시합니다.')
            st.caption('검색 결과와 저장 자료를 활용합니다. 영업 여부·가격·역에서의 거리는 방문 전 확인하세요.')
            for category in req['categories']:
                st.markdown('### '+r.get('activity_labels',{}).get(category,category))
                matches=[p for p in r['activities'] if p.get('activity_category')==category]
                for place in matches: render_place(place)
                if not matches: st.caption('해당 활동의 장소 자료를 확보하지 못했습니다.')
        if r.get('extra_activities'):
            with st.container(border=True):
                st.subheader('함께 해볼 만한 다른 활동')
                st.caption('선택한 역의 저장 자료 중 요청 외 활동입니다. 위 요청 활동 추천과 별도로 표시합니다.')
                for place in r['extra_activities']:
                    st.markdown('**'+place.get('activity_label','기타 활동')+'**')
                    render_place(place)
        with st.expander('다른 후보 역 비교'):
            st.table([{'역':x['station'],'평균(분)':x['mean'],'최대(분)':x['max'],'편차(분)':x['gap']} for x in r['ranking']])
        st.caption('검색 결과는 역 주변 연관성을 바탕으로 하며 실제 도보 거리·운영 상태는 별도 확인이 필요합니다.')
        with st.expander('활동 검색 기준과 결과'):
            st.write(r.get('search_log',[]))
