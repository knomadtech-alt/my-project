from pathlib import Path
import os
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('PM_DATA',str(ROOT/'data')))
TEXT={
'healthy':('Исправно','Қалыпты'), 'bearing_wear':('Износ подшипника','Мойынтіректің тозуы'), 'imbalance':('Дисбаланс','Теңгерімсіздік'), 'misalignment':('Расцентровка','Біліктердің центрлесуінің бұзылуы'), 'winding_overheat':('Перегрев обмотки','Ораманың қызып кетуі'), 'lubrication_loss':('Недостаток смазки','Майлаудың жеткіліксіздігі'), 'overload':('Перегрузка','Шамадан тыс жүктеме'), 'cavitation':('Кавитация','Кавитация')}
TYPES={'motor':('Двигатель','Қозғалтқыш'),'pump':('Насос','Сорғы'),'fan':('Вентилятор','Желдеткіш'),'gearbox':('Редуктор','Редуктор')}
SIGNALS={ 'bearing_wear':['vibration_high_mm_s','bearing_temp_mean_c'], 'imbalance':['vibration_1x_mm_s','vibration_mean_mm_s'], 'misalignment':['vibration_2x_mm_s','coupling_temp_c'], 'winding_overheat':['winding_temp_mean_c','load_pct'], 'lubrication_loss':['bearing_temp_mean_c','vibration_mean_mm_s'], 'overload':['load_pct','current_a'], 'cavitation':['pressure_bar','flow_m3_h','vibration_high_mm_s']}
NAMES={'vibration_high_mm_s':('Высокочастотная вибрация','Жоғары жиілікті діріл','мм/с'), 'vibration_mean_mm_s':('Общая вибрация','Жалпы діріл','мм/с'), 'vibration_1x_mm_s':('Вибрация 1×','1× діріл','мм/с'), 'vibration_2x_mm_s':('Вибрация 2×','2× діріл','мм/с'), 'bearing_temp_mean_c':('Температура подшипника','Мойынтірек температурасы','°C'), 'coupling_temp_c':('Температура муфты','Муфта температурасы','°C'), 'winding_temp_mean_c':('Температура обмотки','Орама температурасы','°C'), 'load_pct':('Нагрузка','Жүктеме','%'), 'current_a':('Ток','Ток','A'), 'pressure_bar':('Давление','Қысым','bar'), 'flow_m3_h':('Расход','Шығын','м³/ч')}
def table_explanation(r, h, k):
 tr=lambda ru,kz:(ru,kz)[k]
 if r.risk_7d < .15:
  return tr('Плановое наблюдение','Жоспарлы бақылау')
 dt=pd.Timestamp(r.date)
 ref=h[(h.asset_id==r.asset_id)&(h.date>=(dt-pd.Timedelta(days=41)).strftime('%Y-%m-%d'))&(h.date<=(dt-pd.Timedelta(days=7)).strftime('%Y-%m-%d'))]
 parts=[]
 for sensor in SIGNALS[r.fault_type][:2]:
  name=NAMES[sensor][k]; unit=NAMES[sensor][2]; value=r[sensor]; med=ref[sensor].median()
  if pd.isna(value):
   parts.append(f"{name} "+tr('нет измерения','өлшем жоқ'))
  elif pd.isna(med):
   parts.append(f"{name} {value:.1f} {unit}")
  else:
   delta=value-med
   direction=tr('выше на','жоғары') if delta>=0 else tr('ниже на','төмен')
   if k==0:
    parts.append(f"{name} {value:.1f} {unit} ({direction} {abs(delta):.1f})")
   else:
    parts.append(f"{name} {value:.1f} {unit} ({abs(delta):.1f} {direction})")
 return ', '.join(parts)+'.'

@st.cache_data
def load():
 t=pd.read_csv(DATA/'test.csv', encoding='utf-8'); a=pd.read_csv(DATA/'assets.csv', encoding='utf-8'); h=pd.read_csv(DATA/'train.csv', encoding='utf-8').drop(columns='fault_7d'); p=pd.read_csv(ROOT/'predictions.csv', encoding='utf-8');
 return t.merge(a[['asset_id','workshop']],on='asset_id').merge(p,on='row_id',validate='one_to_one'),pd.concat([h,t],ignore_index=True).sort_values('date')

def main():
 st.set_page_config(page_title='Heads-Up',layout='wide'); lang=st.sidebar.radio('RU / KZ',['RU','KZ'],horizontal=True); k=int(lang=='KZ'); tr=lambda r,z:(r,z)[k]
 st.title('Heads-Up')
 st.caption(tr('Пульт инженера • Синтетические данные • локальная модель • горизонт 7 дней • риск — некалиброванный индекс модели','Инженер панелі • Синтетикалық деректер • жергілікті модель • 7 күн • калибрленбеген тәуекел индексі'))
 try: d,h=load()
 except FileNotFoundError: st.error(tr('Поместите исходные CSV в папку data и predictions.csv рядом с app.py.','CSV файлдарын data қалтасына, predictions.csv файлын app.py жанына салыңыз.'));st.stop()
 date=st.sidebar.selectbox(tr('Дата','Күні'),sorted(d.date.unique(),reverse=True)); ws=st.sidebar.multiselect(tr('Цех','Цех'),sorted(d.workshop.unique())); ty=st.sidebar.multiselect(tr('Тип','Түрі'),list(TYPES),format_func=lambda t:TYPES[t][k]); day=d[d.date==date]; day=day[day.workshop.isin(ws)] if ws else day; day=day[day.asset_type.isin(ty)] if ty else day
 top=day.nlargest(10,'risk_7d'); cols=st.columns(3); cols[0].metric(tr('Устройства','Жабдық саны'),len(day));cols[1].metric(tr('Высокий риск ≥ 50%','Жоғары тәуекел ≥ 50%'),int(day.risk_7d.ge(.5).sum()));cols[2].metric(tr('Макс. индекс','Ең жоғары индекс'),f'{day.risk_7d.max():.1%}' if len(day) else '—')
 st.subheader(tr('ТОП-10: приоритет осмотра','ТОП-10: тексеру басымдығы')); table=pd.DataFrame({tr('ID','ID'):top.asset_id,tr('Тип','Түрі'):top.asset_type.map(lambda t:TYPES[t][k]),tr('Цех','Цех'):top.workshop,tr('Риск','Тәуекел'):top.risk_7d,tr('Диагноз','Ақау'): [TEXT[f if p>=.15 else 'healthy'][k] for f,p in zip(top.fault_type,top.risk_7d)],tr('Приоритет','Басымдық'): [tr('🔴 Высокий','🔴 Жоғары') if p>=.5 else tr('🟡 Средний','🟡 Орташа') if p>=.15 else tr('🟢 Низкий','🟢 Төмен') for p in top.risk_7d],tr('Пояснение','Түсіндірме'):[table_explanation(r,h,k) for _,r in top.iterrows()]});st.dataframe(table,hide_index=True,width='stretch',column_config={tr('Риск','Тәуекел'):st.column_config.ProgressColumn(format='percent',min_value=0,max_value=1),tr('Пояснение','Түсіндірме'):st.column_config.TextColumn(width=950)})
 if top.empty:return
 aid=st.selectbox(tr('Карточка устройства','Жабдық картасы'),top.asset_id.tolist()); r=top[top.asset_id==aid].iloc[0]; history=h[(h.asset_id==aid)&(h.date<=date)].copy(); history.date=pd.to_datetime(history.date); dt=pd.Timestamp(date); recent=history[history.date>=dt-pd.Timedelta(days=29)]; ref=history[(history.date>=dt-pd.Timedelta(days=41))&(history.date<=dt-pd.Timedelta(days=7))]; fault=r.fault_type; st.subheader(f'{aid} · {TEXT[fault if r.risk_7d>=.15 else "healthy"][k]}'); st.metric(tr('Индекс риска','Тәуекел индексі'),f'{r.risk_7d:.1%}'); st.write(tr('Осмотреть в течение 1 дня','1 күн ішінде тексеру') if r.risk_7d>=.5 else tr('Осмотреть в течение 3–7 дней','3–7 күн ішінде тексеру') if r.risk_7d>=.15 else tr('Плановое наблюдение','Жоспарлы бақылау'))
 st.caption(tr('Показатели, связанные с предполагаемым типом неисправности. Историческая медиана — ориентир, не норматив и не SHAP.','Болжамды ақауға қатысты көрсеткіштер. Тарихи медиана — бағдар, норматив немесе SHAP емес.'))
 for s in SIGNALS[fault]:
  name=NAMES[s][k]; unit=NAMES[s][2]; v=r[s]; med=ref[s].median(); chart=recent.set_index('date')[[s]].rename(columns={s:name}); chart[tr('Историческая медиана','Тарихи медиана')]=med
  if pd.notna(v) and pd.notna(med):st.write(f'**{name}:** {v:.2f} {unit}; '+tr('отличие от исторической медианы','тарихи медианадан айырмасы')+f' {v-med:+.2f} {unit}.')
  else:st.write(f'**{name}:** '+tr('недостаточно измерений','өлшеулер жеткіліксіз'))
  st.line_chart(chart)
 exfile=ROOT/'explanations.csv'
 if exfile.exists():
  ex=pd.read_csv(exfile, encoding='utf-8'); ex=ex[ex.row_id==r.row_id]
  if not ex.empty:
   with st.expander(tr('Вклад признаков модели (TreeSHAP)','Модель белгілерінің үлесі (TreeSHAP)')):
    st.caption(tr('Вклад в логарифм шансов; не причинное объяснение.','Логарифмдік мүмкіндікке үлес; себептік түсіндірме емес.'))
    for i in range(1,4): st.write(f"{ex.iloc[0][f'feature_{i}']}: {ex.iloc[0][f'contribution_{i}']:+.3f}")
 st.caption(tr('Пороги приоритета 15% и 50% выбраны для интерфейса; не являются промышленными нормативами.','15% және 50% шектері интерфейс үшін таңдалған; өндірістік норматив емес.'))
if __name__=='__main__':main()
