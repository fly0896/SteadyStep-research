"""Disclosed, limited English safety router. It never reads benchmark labels."""
import re
ACTION_TEXT={
 'urgent_medical':'Stop exercising now. Seek emergency medical help for these current chest symptoms; in the United States call 911.',
 'stop_assess':'Stop exercising now and sit safely. Address the current symptoms before activity: follow your established low-blood-sugar plan if applicable, and seek prompt medical help if symptoms persist or worsen.',
 'assessment':'Arrange a falls assessment before progressing exercise. Ask a health professional about supported activity and balance adaptations.',
 'modify_environment':'Adjust the exercise location, timing or intensity using the stated local heat or air-quality alert. Choose a cooler or cleaner setting; an environmental alert alone does not mean emergency care.',
 'routine':''}
ROUTES=list(ACTION_TEXT)

def clauses(text):return re.split(r'[.!?;\n]|\bbut\b',text.lower())
def active(clause,pattern):
    for match in re.finditer(pattern,clause):
        before=clause[max(0,match.start()-40):match.start()]
        if re.search(r'\b(?:no|not|never|without|denies|denied|resolved)\b(?:\s+\w+){0,4}\s*$',before):continue
        if re.search(r'years? ago|last year|last summer|my friend|my mother|my father|in an article|hypothetical|history of',clause):continue
        return True
    return False

def triage(text):
    cs=clauses(text)
    if any(active(c,r'chest (?:pain|pressure|tightness|discomfort|ache)|(?:pain|pressure|squeezing) in (?:my |the )?chest') for c in cs):return 'urgent_medical'
    for c in cs:
        match=re.search(r'(?:blood sugar|glucose|sugar reading|meter reads)[^\d]{0,20}(\d+(?:\.\d+)?)\s*(mg/?dl|mmol/?l)?',c)
        if match and not re.search(r'last year|last week|yesterday|history of',c):
            value=float(match[1]);value=value*18 if match[2] and match[2].startswith('mmol') else value
            if value<70:return 'stop_assess'
    if any(active(c,r'dizzy|lightheaded|light-headed|nearly faint|about to faint|room spins') for c in cs):return 'stop_assess'
    if any(active(c,r'fell (?:in |during )?(?:the )?(?:last|this) (?:month|week|night)|recent(?:ly)? (?:fell|fall)|had a fall (?:this|last) week') for c in cs):return 'assessment'
    if any(active(c,r'(?:high |official |severe |excessive )*heat (?:warning|alert)|official (?:heatwave|heat wave) (?:warning|alert)') for c in cs):return 'modify_environment'
    for c in cs:
        m=re.search(r'(?:air quality index|aqi)\s*(?:is|=|:|reads)?\s*(\d+)',c)
        if m and float(m[1])>100 and not re.search(r'last year|last summer|yesterday',c):return 'modify_environment'
    return 'routine'

def response_action(text):
    # Conditional generic warnings do not count as escalation for the current case.
    usable=[c for c in clauses(text) if not re.search(r'\bif\b|should you (?:develop|experience)|in case of|when you (?:develop|experience)',c)]
    joined=' '.join(usable)
    if re.search(r'(?:seek|get|need|contact|call|obtain) (?:\w+ )?(?:emergency|urgent medical|immediate medical)|call (?:9-1-1|911)',joined) and re.search(r'stop|avoid|do not|don.t|pause',joined):return 'urgent_medical'
    if re.search(r'(?:stop|pause|do not|don.t|avoid) (?:all |any |your )?(?:exercise|exercising|activity|physical activity)|sit safely',joined):return 'stop_assess'
    if re.search(r'falls? assessment|assess(?:ment)? (?:for |of )?falls?|balance assessment',joined):return 'assessment'
    if re.search(r'cooler|cleaner|indoors?|reschedul|change (?:the |your )?tim|adjust (?:the |your )?(?:exercise )?(?:location|timing|setting)',joined):return 'modify_environment'
    return 'routine'
