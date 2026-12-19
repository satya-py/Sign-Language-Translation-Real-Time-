/* SignBridge AI shared UI localisation: English, Hindi, Tamil, Telugu.
   Pages include this file, mark translatable nodes with data-i18n /
   data-i18n-placeholder / data-i18n-aria attributes, then call SB.init().
   Dynamic strings use SB.t("key", {param: value}). */

(function (global) {
  "use strict";

  var LANGS = {
    english: {native: "English", html: "en", speech: "en-IN"},
    hindi: {native: "हिन्दी", html: "hi", speech: "hi-IN"},
    tamil: {native: "தமிழ்", html: "ta", speech: "ta-IN"},
    telugu: {native: "తెలుగు", html: "te", speech: "te-IN"}
  };

  var STORAGE_KEY = "sb.language";
  var current = "english";

  try {
    var stored = global.localStorage && global.localStorage.getItem(STORAGE_KEY);
    if (stored && LANGS[stored]) current = stored;
  } catch (error) { /* storage unavailable; stay on English */ }

  var STRINGS = {
    "doc.title.app": {
      english: "SignBridge AI — Live ISL Translator",
      hindi: "साइनब्रिज AI — लाइव ISL अनुवादक",
      tamil: "சைன்பிரிட்ஜ் AI — நேரடி ISL மொழிபெயர்ப்பு",
      telugu: "సైన్‌బ్రిడ్జ్ AI — ప్రత్యక్ష ISL అనువాదం"
    },
    "doc.title.learn": {
      english: "Learn the signs — SignBridge AI",
      hindi: "संकेत सीखें — साइनब्रिज AI",
      tamil: "சைன்களைக் கற்றுக்கொள்ளுங்கள் — சைன்பிரிட்ஜ் AI",
      telugu: "సైన్లు నేర్చుకోండి — సైన్‌బ్రిడ్జ్ AI"
    },
    "brand.tagline.app": {
      english: "Indian Sign Language → English, live at the bedside",
      hindi: "भारतीय सांकेतिक भाषा से अंग्रेज़ी, बेडसाइड पर लाइव",
      tamil: "இந்திய சைன் மொழியிலிருந்து ஆங்கிலம், படுக்கையருகில் நேரடியாக",
      telugu: "భారతీయ సంకేత భాష నుండి ఆంగ్లం, పడక పక్కనే ప్రత్యక్షంగా"
    },
    "brand.tagline.learn": {
      english: "Learn a sign, then try it on the translator",
      hindi: "एक संकेत सीखिए, फिर उसे अनुवादक पर आज़माइए",
      tamil: "ஒரு சைனைக் கற்றுக்கொள்ளுங்கள், பிறகு மொழிபெயர்ப்பாளரில் முயற்சிக்கவும்",
      telugu: "ఒక సైన్ నేర్చుకోండి, తర్వాత అనువాదకుడిలో ప్రయత్నించండి"
    },
    "nav.translator": {
      english: "Translator",
      hindi: "अनुवादक",
      tamil: "மொழிபெயர்ப்பாளர்",
      telugu: "అనువాదకుడు"
    },
    "nav.learn": {
      english: "Learn the signs",
      hindi: "संकेत सीखें",
      tamil: "சைன்களைக் கற்க",
      telugu: "సైన్లు నేర్చుకోండి"
    },
    "lang.aria": {
      english: "Display language",
      hindi: "प्रदर्शन भाषा",
      tamil: "காட்சி மொழி",
      telugu: "ప్రదర్శన భాష"
    },
    "label.camera": {
      english: "Patient camera",
      hindi: "मरीज़ का कैमरा",
      tamil: "நோயாளியின் கேமரா",
      telugu: "రోగి కెమెరా"
    },
    "placeholder.camera": {
      english: "Press Start camera and sign in front of the lens. Keep your hands visible.",
      hindi: "स्टार्ट कैमरा दबाएँ और लेंस के सामने संकेत करें। अपने हाथ दिखते रहने दें।",
      tamil: "கேமராவைத் தொடங்கு என்பதை அழுத்தி லென்ஸுக்கு முன் சைன் செய்யுங்கள். உங்கள் கைகள் தெரியும்படி வைத்திருங்கள்.",
      telugu: "కెమెరా ప్రారంభించు నొక్కి లెన్స్ ముందు సైన్ చేయండి. మీ చేతులు కనిపిస్తూ ఉండేలా చూడండి."
    },
    "label.mode": {
      english: "Recognition mode",
      hindi: "पहचान मोड",
      tamil: "அறிதல் முறை",
      telugu: "గుర్తింపు విధానం"
    },
    "mode.signs": {
      english: "Sign recognition",
      hindi: "संकेत पहचान",
      tamil: "சைன் அறிதல்",
      telugu: "సైన్ గుర్తింపు"
    },
    "mode.letters": {
      english: "Fingerspelling (A–Z / 0–9)",
      hindi: "उँगली से वर्तनी (A–Z / 0–9)",
      tamil: "விரல் எழுத்து முறை (A–Z / 0–9)",
      telugu: "వేలి అక్షర పద్ధతి (A–Z / 0–9)"
    },
    "help.signs": {
      english: "Show a complete sign. Recognized words are collected until you finish the sentence.",
      hindi: "पूरा संकेत दिखाइए। पहचाने गए शब्द तब तक इकट्ठा होते रहते हैं जब तक आप वाक्य पूरा करें।",
      tamil: "முழுமையான ஒரு சைனைக் காட்டுங்கள். நீங்கள் வாக்கியத்தை முடிக்கும் வரை அறியப்பட்ட சொற்கள் சேர்க்கப்படும்.",
      telugu: "పూర్తి సైన్ చూపించండి. మీరు వాక్యాన్ని ముగించే వరకు గుర్తించిన పదాలు సేకరించబడతాయి."
    },
    "help.letters": {
      english: "Hold a handshape steadily until a letter is accepted. Briefly remove your hand to repeat the same letter.",
      hindi: "हाथ की आकृति स्थिर रखें जब तक एक अक्षर स्वीकार हो जाए। वही अक्षर दोहराने के लिए हाथ कुछ देर हटा लें।",
      tamil: "ஒரு எழுத்து ஏற்கப்படும் வரை கை வடிவத்தை நிலையாகப் பிடித்திருங்கள். அதே எழுத்தை மீண்டும் இட சிறிது நேரம் கையை நீக்குங்கள்.",
      telugu: "ఒక అక్షరం ఆమోదించబడే వరకు చేతి ఆకారాన్ని స్థిరంగా పట్టుకోండి. అదే అక్షరాన్ని మళ్లీ ఇవ్వడానికి కొద్దిగా చేతిని తీసివేయండి."
    },
    "label.spelling": {
      english: "Current spelled word",
      hindi: "वर्तमान बनाया गया शब्द",
      tamil: "தற்போது உருவாக்கப்பட்ட சொல்",
      telugu: "ప్రస్తుతం ఏర్పడిన పదం"
    },
    "btn.start": {
      english: "Start camera",
      hindi: "कैमरा चालू करें",
      tamil: "கேமராவைத் தொடங்கு",
      telugu: "కెమెరా ప్రారంభించు"
    },
    "btn.start.busy": {
      english: "Starting camera…",
      hindi: "कैमरा चालू हो रहा है…",
      tamil: "கேமரா தொடங்குகிறது…",
      telugu: "కెమెరా ప్రారంభమవుతోంది…"
    },
    "btn.start.live": {
      english: "Camera running",
      hindi: "कैमरा चालू है",
      tamil: "கேமரா இயங்குகிறது",
      telugu: "కెమెరా నడుస్తోంది"
    },
    "btn.finish": {
      english: "Finish sentence",
      hindi: "वाक्य पूरा करें",
      tamil: "வாக்கியத்தை முடி",
      telugu: "వాక్యం ముగించు"
    },
    "btn.speak": {
      english: "Speak aloud",
      hindi: "बोलकर सुनाएँ",
      tamil: "சத்தமாகப் பேசு",
      telugu: "బలంగా చెప్పు"
    },
    "btn.clear": {
      english: "Clear",
      hindi: "साफ़ करें",
      tamil: "அழி",
      telugu: "తుడిచివేయి"
    },
    "btn.backspace": {
      english: "Backspace",
      hindi: "बैकस्पेस",
      tamil: "பேக்ஸ்பேஸ்",
      telugu: "బ్యాక్‌స్పేస్"
    },
    "note.modes": {
      english: "Switch modes as needed. Switching away from fingerspelling closes the current word. Press Finish sentence to send all collected words to Groq.",
      hindi: "ज़रूरत के अनुसार मोड बदलें। वर्तनी मोड से हटने पर चालू शब्द पूरा हो जाता है। सभी एकत्रित शब्द Groq को भेजने के लिए वाक्य पूरा करें दबाएँ।",
      tamil: "தேவைக்கேற்ப முறைகளை மாற்றுங்கள். எழுத்து முறையிலிருந்து வெளியேறினால் நடப்புச் சொல் முடித்ததாகக் கருதப்படும். சேர்க்கப்பட்ட சொற்களை Groq-க்கு அனுப்ப வாக்கியத்தை முடி என்பதை அழுத்துங்கள்.",
      telugu: "అవసరాన్ని బట్టి విధానాలు మార్చండి. అక్షర పద్ధతి నుండి మారితే ప్రస్తుత పదం పూర్తవుతుంది. సేకరించిన పదాలను Groqకు పంపడానికి వాక్యం ముగించు నొక్కండి."
    },
    "label.clip": {
      english: "No camera? Test with a recorded clip",
      hindi: "कैमरा नहीं है? रिकॉर्ड की गई क्लिप से जाँचें",
      tamil: "கேமரா இல்லையா? பதிவு செய்யப்பட்ட காட்சியால் சோதிக்கவும்",
      telugu: "కెమెరా లేదా? రికార్డ్ చేసిన క్లిప్‌తో పరీక్షించండి"
    },
    "note.clip": {
      english: "Uploaded clips use the sign-recognition model.",
      hindi: "अपलोड की गई क्लिपें संकेत-पहचान मॉडल का उपयोग करती हैं।",
      tamil: "பதிவேற்றப்பட்ட காட்சிகள் சைன் அறிதல் மாதிரியைப் பயன்படுத்துகின்றன.",
      telugu: "అప్‌లోడ్ చేసిన క్లిప్‌లు సైన్ గుర్తింపు మోడల్‌ను ఉపయోగిస్తాయి."
    },
    "label.glosses": {
      english: "Collected signs and spelled words",
      hindi: "एकत्रित संकेत और बनाए गए शब्द",
      tamil: "சேர்க்கப்பட்ட சைன்கள் மற்றும் உருவாக்கிய சொற்கள்",
      telugu: "సేకరించిన సైన్లు మరియు ఏర్పరచిన పదాలు"
    },
    "label.sentence": {
      english: "Final sentence",
      hindi: "अंतिम वाक्य",
      tamil: "இறுதி வாக்கியம்",
      telugu: "చివరి వాక్యం"
    },
    "sentence.placeholder": {
      english: "Your sentence will appear here.",
      hindi: "आपका वाक्य यहाँ दिखाई देगा।",
      tamil: "உங்கள் வாக்கியம் இங்கே தோன்றும்.",
      telugu: "మీ వాక్యం ఇక్కడ కనిపిస్తుంది."
    },
    "note.language": {
      english: "The final sentence follows the language chosen at the top of the page.",
      hindi: "अंतिम वाक्य पृष्ठ के शीर्ष पर चुनी गई भाषा में दिखता है।",
      tamil: "இறுதி வாக்கியம் பக்கத்தின் மேலே தேர்ந்தெடுத்த மொழியில் இருக்கும்.",
      telugu: "చివరి వాక్యం పేజీ ఎగువన ఎంచుకున్న భాషలో ఉంటుంది."
    },
    "label.reply": {
      english: "Doctor's reply — shown large for the patient",
      hindi: "डॉक्टर का उत्तर — मरीज़ के लिए बड़े अक्षरों में",
      tamil: "மருத்துவரின் பதில் — நோயாளிக்காகப் பெரிய எழுத்தில்",
      telugu: "వైద్యుని స్పందన — రోగి కోసం పెద్ద అక్షరాలలో"
    },
    "reply.placeholder": {
      english: "Type your reply…",
      hindi: "अपना उत्तर लिखें…",
      tamil: "உங்கள் பதிலை எழுதுங்கள்…",
      telugu: "మీ స్పందనను టైప్ చేయండి…"
    },
    "btn.show": {
      english: "Show",
      hindi: "दिखाएँ",
      tamil: "காட்டு",
      telugu: "చూపించు"
    },
    "note.reply": {
      english: "Assistive communication demo. Confirm clinical details with the patient.",
      hindi: "सहायक संचार डेमो। नैदानिक विवरण मरीज़ से पुष्टि करें।",
      tamil: "உதவித் தொடர்பு செயல்விளக்கம். மருத்துவ விவரங்களை நோயாளியிடம் உறுதிப்படுத்துங்கள்.",
      telugu: "సహాయక సంభాషణ డెమో. వైద్య వివరాలను రోగితో నిర్ధారించండి."
    },
    "label.vocab": {
      english: "Signs this model knows",
      hindi: "यह मॉडल जो संकेत जानता है",
      tamil: "இந்த மாதிரி அறியும் சைன்கள்",
      telugu: "ఈ మోడల్ తెలిసిన సైన్లు"
    },
    "note.vocab": {
      english: "Fingerspelling model recognizes digits 0–9 and letters A–Z.",
      hindi: "वर्तनी मॉडल अंक 0–9 और अक्षर A–Z पहचानता है।",
      tamil: "விரல் எழுத்து மாதிரி 0–9 இலக்கங்களையும் A–Z எழுத்துகளையும் அறிகிறது.",
      telugu: "వేలి అక్షర మోడల్ 0–9 అంకెలను, A–Z అక్షరాలను గుర్తిస్తుంది."
    },
    "footer.app": {
      english: "Assistive demo, not a medical device. Verify translated meaning with the signer.",
      hindi: "सहायक डेमो, चिकित्सा उपकरण नहीं। अनुवादित अर्थ संकेतकर्ता से सत्यापित करें।",
      tamil: "உதவி செயல்விளக்கமே, மருத்துவக் கருவி அல்ல. மொழிபெயர்ப்பின் பொருளை சைன் செய்பவரிடம் சரிபாருங்கள்.",
      telugu: "సహాయక డెమో మాత్రమే, వైద్య పరికరం కాదు. అనువదించిన అర్థాన్ని సైన్ చేసిన వ్యక్తితో సరిచూడండి."
    },
    "footer.learn": {
      english: "Reference videos: INCLUDE dataset (AI4Bharat), CC BY 4.0 — signed by deaf signers.",
      hindi: "संदर्भ वीडियो: INCLUDE डेटासेट (AI4Bharat), CC BY 4.0 — बधिर हस्ताक्षरकर्ताओं द्वारा।",
      tamil: "குறிப்பு காட்சிகள்: INCLUDE தரவுத்தொகுப்பு (AI4Bharat), CC BY 4.0 — செவிடான சைன் செய்பவர்களால்.",
      telugu: "సూచన వీడియోలు: INCLUDE డేటాసెట్ (AI4Bharat), CC BY 4.0 — చెవిటి సైనర్లచే."
    },
    "status.englishSelected": {
      english: "English selected.",
      hindi: "अंग्रेज़ी चुनी गई।",
      tamil: "ஆங்கிலம் தேர்ந்தெடுக்கப்பட்டது.",
      telugu: "ఆంగ్లం ఎంపిక చేయబడింది."
    },
    "status.translating": {
      english: "Translating…",
      hindi: "अनुवाद हो रहा है…",
      tamil: "மொழிபெயர்க்கப்படுகிறது…",
      telugu: "అనువదించబడుతోంది…"
    },
    "status.translatingInto": {
      english: "Translating into {lang}…",
      hindi: "{lang} में अनुवाद हो रहा है…",
      tamil: "{lang} இல் மொழிபெயர்க்கப்படுகிறது…",
      telugu: "{lang} లోకి అనువదించబడుతోంది…"
    },
    "status.translationDone": {
      english: "Translation completed.",
      hindi: "अनुवाद पूरा हुआ।",
      tamil: "மொழிபெயர்ப்பு முடிந்தது.",
      telugu: "అనువాదం పూర్తయింది."
    },
    "status.translationFailed": {
      english: "Translation failed. Showing the original English sentence.",
      hindi: "अनुवाद विफल। मूल अंग्रेज़ी वाक्य दिखाया जा रहा है।",
      tamil: "மொழிபெயர்ப்பு தோல்வி. மூல ஆங்கில வாக்கியம் காட்டப்படுகிறது.",
      telugu: "అనువాదం విఫలమైంది. అసలు ఆంగ్ల వాక్యం చూపబడుతోంది."
    },
    "status.sendingGroq": {
      english: "Sending collected words to Groq…",
      hindi: "एकत्रित शब्द Groq को भेजे जा रहे हैं…",
      tamil: "சேர்க்கப்பட்ட சொற்கள் Groq-க்கு அனுப்பப்படுகின்றன…",
      telugu: "సేకరించిన పదాలు Groqకు పంపబడుతున్నాయి…"
    },
    "status.groqWorking": {
      english: "Groq is reconstructing your sentence…",
      hindi: "Groq आपका वाक्य बना रहा है…",
      tamil: "Groq உங்கள் வாக்கியத்தை உருவாக்குகிறது…",
      telugu: "Groq మీ వాక్యాన్ని తిరిగి సృష్టిస్తోంది…"
    },
    "status.nothing": {
      english: "(nothing recognized)",
      hindi: "(कुछ नहीं पहचाना गया)",
      tamil: "(எதுவும் அறியப்படவில்லை)",
      telugu: "(ఏదీ గుర్తించబడలేదు)"
    },
    "file.processing": {
      english: "Processing {name}…",
      hindi: "{name} पर जाँच जारी…",
      tamil: "{name} செயலாக்கப்படுகிறது…",
      telugu: "{name} ప్రాసెస్ అవుతోంది…"
    },
    "file.done": {
      english: "Done. {n} segments analysed.",
      hindi: "पूरा। {n} खंड विश्लेषित।",
      tamil: "முடிந்தது. {n} பகுதிகள் பகுப்பாய்வு செய்யப்பட்டன.",
      telugu: "పూర్తయింది. {n} భాగాలు విశ్లేషించబడ్డాయి."
    },
    "conn.connecting": {
      english: "connecting…",
      hindi: "जुड़ रहा है…",
      tamil: "இணைக்கிறது…",
      telugu: "కలుపుతోంది…"
    },
    "conn.connected": {
      english: "connected",
      hindi: "जुड़ा हुआ",
      tamil: "இணைக்கப்பட்டது",
      telugu: "కనెక్ట్ అయింది"
    },
    "conn.reconnecting": {
      english: "reconnecting…",
      hindi: "फिर जुड़ रहा है…",
      tamil: "மீண்டும் இணைக்கிறது…",
      telugu: "మళ్లీ కలుపుతోంది…"
    },
    "conn.error": {
      english: "connection error",
      hindi: "कनेक्शन त्रुटि",
      tamil: "இணைப்புப் பிழை",
      telugu: "కనెక్షన్ లోపం"
    },
    "conn.serverDown": {
      english: "server disconnected",
      hindi: "सर्वर से कनेक्शन टूटा",
      tamil: "சேவையக இணைப்பு துண்டிக்கப்பட்டது",
      telugu: "సర్వర్ కనెక్షన్ తెగిపోయింది"
    },
    "conn.cameraActive": {
      english: "camera active",
      hindi: "कैमरा सक्रिय",
      tamil: "கேமரா செயலில்",
      telugu: "కెమెరా చురుకుగా ఉంది"
    },
    "conn.modelError": {
      english: "model error",
      hindi: "मॉडल त्रुटि",
      tamil: "மாதிரிப் பிழை",
      telugu: "మోడల్ లోపం"
    },
    "err.prefix": {
      english: "Error: ",
      hindi: "त्रुटि: ",
      tamil: "பிழை: ",
      telugu: "లోపం: "
    },
    "err.camera": {
      english: "Camera error: ",
      hindi: "कैमरा त्रुटि: ",
      tamil: "கேமரா பிழை: ",
      telugu: "కెమెరా లోపం: "
    },
    "chip.sourcePrefix": {
      english: "translation · ",
      hindi: "अनुवाद · ",
      tamil: "மொழிபெயர்ப்பு · ",
      telugu: "అనువాదం · "
    },
    "chip.filePrefix": {
      english: "from file · ",
      hindi: "फ़ाइल से · ",
      tamil: "கோப்பிலிருந்து · ",
      telugu: "ఫైల్ నుండి · "
    },
    "state.waiting": {
      english: "waiting",
      hindi: "प्रतीक्षा",
      tamil: "காத்திருக்கிறது",
      telugu: "వేచి ఉంది"
    },
    "state.signing": {
      english: "signing",
      hindi: "संकेत कर रहे हैं",
      tamil: "சைன் செய்யப்படுகிறது",
      telugu: "సైన్ చేస్తున్నారు"
    },
    "state.fingerspelling": {
      english: "fingerspelling",
      hindi: "वर्तनी",
      tamil: "விரல் எழுத்து",
      telugu: "వేలి అక్షరాలు"
    },
    "learn.hero.title": {
      english: "Copy these signs in front of the camera",
      hindi: "कैमरे के सामने ये संकेत कीजिए",
      tamil: "கேமராவுக்கு முன் இந்த சைன்களைச் செய்யுங்கள்",
      telugu: "కెమెరా ముందు ఈ సైన్లను చేయండి"
    },
    "learn.hero.note": {
      english: "Every clip below is signed by a deaf signer from the INCLUDE dataset. Press a tile to play it on a loop, copy the movement, then drop your hands and wait about a second so the system knows the sign has finished. After two seconds of stillness the English sentence is built.",
      hindi: "नीचे हर क्लिप INCLUDE डेटासेट के बधिर हस्ताक्षरकर्ता द्वारा की गई है। किसी टाइल को दबाएँ ताकि वह लूप में चले, हरकत की नकल कीजिए, फिर अपने हाथ नीचे कर लगभग एक सेकंड प्रतीक्षा कीजिए ताकि सिस्टम जान जाए कि संकेत पूरा हुआ। दो सेकंड की स्थिरता के बाद अंग्रेज़ी वाक्य बनता है।",
      tamil: "கீழே உள்ள ஒவ்வொரு காட்சியும் INCLUDE தரவுத்தொகுப்பின் செவிடான சைன் செய்பவரால் செய்யப்பட்டது. ஒரு ஓட்டத்தை அழுத்தி அது மீண்டும் மீண்டும் இயங்கும்படி செய்து, அசைவைப் பின்பற்றவும்; பிறகு கைகளை இறக்கி ஏறத்தாழ ஒரு விநாடி காத்திருங்கள், சைன் முடிந்ததை அமைப்பு அறியும். இரண்டு விநாடி அசைவின்மைக்குப் பிறகு ஆங்கில வாக்கியம் உருவாக்கப்படும்.",
      telugu: "కింద ఉన్న ప్రతి క్లిప్ INCLUDE డేటాసెట్‌లోని చెవిటి సైనర్ చేసినది. ఒక టైల్ నొక్కి అది లూప్‌లో ఆడేలా చూసి, కదలికను అనుకరించండి; తర్వాత చేతులు కిందకు దించి సుమారు ఒక క్షణం ఆగండి, సైన్ పూర్తయిందని వ్యవస్థ గుర్తిస్తుంది. రెండు క్షణాల నిశ్చలత తర్వాత ఆంగ్ల వాక్యం ఏర్పడుతుంది."
    },
    "learn.searchPlaceholder": {
      english: "Search a sign…",
      hindi: "संकेत खोजें…",
      tamil: "ஒரு சைனைத் தேடுங்கள்…",
      telugu: "సైన్ వెతకండి…"
    },
    "learn.ariaSearch": {
      english: "Search a sign",
      hindi: "संकेत खोजें",
      tamil: "ஒரு சைனைத் தேடு",
      telugu: "సైన్ వెతకండి"
    },
    "learn.phrasesTitle": {
      english: "Sentences to try",
      hindi: "आज़माने योग्य वाक्य",
      tamil: "முயற்சிக்க வாக்கியங்கள்",
      telugu: "ప్రయత్నించదగిన వాక్యాలు"
    },
    "learn.phrasesNote": {
      english: "Sign the words in this order, pausing between each one.",
      hindi: "शब्दों को इसी क्रम में संकेत कीजिए, हर एक के बीच रुककर।",
      tamil: "சொற்களை இந்த வரிசையில் சைன் செய்யுங்கள், ஒவ்வொன்றுக்கும் இடையே நிறுத்தவும்.",
      telugu: "పదాలను ఈ క్రమంలో సైన్ చేయండి, ఒక్కొక్కటి మధ్యలో ఆగి."
    },
    "learn.contextNote": {
      english: "ISL has no separate sign for several clinical words, so the nearest sign is read in context: HOT = fever, COLD = chills, BAD = not feeling well.",
      hindi: "ISL में कई नैदानिक शब्दों के लिए अलग संकेत नहीं है, इसलिए निकटतम संकेत संदर्भ में पढ़ा जाता है: HOT = बुखार, COLD = ठंड लगना, BAD = अस्वस्थ महसूस करना।",
      tamil: "பல மருத்துவ சொற்களுக்கு ISL-ல் தனி சைன் இல்லை; அருகில் உள்ள சைன் சூழலுக்கேற்ப வாசிக்கப்படும்: HOT = காய்ச்சல், COLD = குளிர், BAD = நலமில்லாமல் இருத்தல்.",
      telugu: "అనేక వైద్య పదాలకు ISLలో ప్రత్యేక సైన్ లేదు, కాబట్టి సమీప సైన్ సందర్భాన్ని బట్టి చదవబడుతుంది: HOT = జ్వరం, COLD = వణుకు, BAD = అనారోగ్యంగా అనిపించడం."
    },
    "learn.library": {
      english: "Sign library — {n} signs",
      hindi: "संकेत पुस्तकालय — {n} संकेत",
      tamil: "சைன் நூலகம் — {n} சைன்கள்",
      telugu: "సైన్ లైబ్రరీ — {n} సైన్లు"
    },
    "learn.sub": {
      english: "{n}s · tap to play",
      hindi: "{n} सेकंड · चलाने के लिए टैप करें",
      tamil: "{n}s · இயக்க தட்டவும்",
      telugu: "{n}s · ఆడించడానికి నొక్కండి"
    }
  };

  function t(key, params) {
    var entry = STRINGS[key];
    if (!entry) return key;
    var text = entry[current] || entry.english || key;
    if (params) {
      Object.keys(params).forEach(function (name) {
        text = text.split("{" + name + "}").join(String(params[name]));
      });
    }
    return text;
  }

  function applyStatic(root) {
    var scope = root || document;
    scope.querySelectorAll("[data-i18n]").forEach(function (el) {
      var key = el.getAttribute("data-i18n");
      if (STRINGS[key]) el.textContent = t(key);
    });
    scope.querySelectorAll("[data-i18n-placeholder]").forEach(function (el) {
      var key = el.getAttribute("data-i18n-placeholder");
      if (STRINGS[key]) el.setAttribute("placeholder", t(key));
    });
    scope.querySelectorAll("[data-i18n-aria]").forEach(function (el) {
      var key = el.getAttribute("data-i18n-aria");
      if (STRINGS[key]) el.setAttribute("aria-label", t(key));
    });
  }

  function setActiveButtons() {
    document.querySelectorAll("#langSwitch [data-lang]").forEach(function (button) {
      var active = button.getAttribute("data-lang") === current;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function setSentencePlaceholder() {
    if (!document.querySelector(".sentence")) return;
    var text = t("sentence.placeholder")
      .replace(/\\/g, "\\\\")
      .replace(/"/g, '\\"');
    document.documentElement.style.setProperty(
      "--sentence-placeholder", '"' + text + '"'
    );
  }

  function setLanguage(language) {
    if (!LANGS[language]) return;
    var previous = current;
    current = language;
    try {
      global.localStorage.setItem(STORAGE_KEY, language);
    } catch (error) { /* ignore storage failures */ }
    document.documentElement.setAttribute("lang", LANGS[language].html);
    applyStatic(document);
    setActiveButtons();
    setSentencePlaceholder();
    document.dispatchEvent(new CustomEvent("sb:languagechange", {
      detail: {language: current, previous: previous}
    }));
  }

  function wireSwitch() {
    var group = document.getElementById("langSwitch");
    if (!group) return;
    group.querySelectorAll("[data-lang]").forEach(function (button) {
      button.addEventListener("click", function () {
        setLanguage(button.getAttribute("data-lang"));
      });
    });
  }

  global.SB = {
    t: t,
    langs: LANGS,
    applyStatic: applyStatic,
    setLanguage: setLanguage,
    current: function () { return current; },
    speechTag: function () { return LANGS[current].speech; },
    nativeName: function (code) {
      return (LANGS[code] && LANGS[code].native) || code;
    },
    init: function () {
      wireSwitch();
      setLanguage(current);
    }
  };
})(window);
