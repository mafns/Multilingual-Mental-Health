// Patient-facing strings for the intake flow. Non-English text needs
// native-speaker and clinical review before real deployment.

export type IntakeLanguage = "en" | "hi" | "ar" | "fil";

export const RTL_LANGUAGES = new Set<string>(["ar"]);

export const isRtl = (language: string) => RTL_LANGUAGES.has(language);

export interface IntakeStrings {
  consentTitle: string;
  consentIntro: string;
  recordingConsent: string;
  aiConsent: string;
  consentRequired: string;
  emergencyNotice: string;
  emergencyCall: string;
  back: string;
  continue: string;
  crisisTitle: string;
  directAssistance: string;
  availability: string;
  emergencyLabel: string;
}

export const STRINGS: Record<IntakeLanguage, IntakeStrings> = {
  en: {
    consentTitle: "Before we begin",
    consentIntro:
      "This intake is a voice conversation with an AI assistant. It does not replace a clinician, and it cannot respond to emergencies.",
    recordingConsent:
      "I agree that my voice will be recorded and transcribed, and that the recording and transcript will be stored and shared with my healthcare team.",
    aiConsent:
      "I understand that an AI system will ask me questions and prepare a summary for a clinician, who will review it. I can stop at any time.",
    consentRequired: "Please agree to both items to continue.",
    emergencyNotice: "If you are in danger right now, do not use this app.",
    emergencyCall: "Call",
    back: "Back",
    continue: "Agree and start",
    crisisTitle: "We want to keep you safe",
    directAssistance: "Direct assistance",
    availability: "Free, confidential support",
    emergencyLabel: "Emergency",
  },
  hi: {
    consentTitle: "शुरू करने से पहले",
    consentIntro:
      "यह इंटेक एक AI सहायक के साथ आवाज़ में बातचीत है। यह किसी डॉक्टर की जगह नहीं लेता और आपात स्थिति में मदद नहीं कर सकता।",
    recordingConsent:
      "मैं सहमत हूँ कि मेरी आवाज़ रिकॉर्ड और लिखित की जाएगी, और रिकॉर्डिंग व लिखित पाठ सुरक्षित रखकर मेरी स्वास्थ्य टीम के साथ साझा किया जाएगा।",
    aiConsent:
      "मैं समझता/समझती हूँ कि एक AI प्रणाली मुझसे सवाल पूछेगी और एक डॉक्टर के लिए सारांश तैयार करेगी, जिसकी डॉक्टर समीक्षा करेंगे। मैं कभी भी रुक सकता/सकती हूँ।",
    consentRequired: "आगे बढ़ने के लिए कृपया दोनों बातों पर सहमति दें।",
    emergencyNotice: "अगर आप अभी खतरे में हैं, तो इस ऐप का उपयोग न करें।",
    emergencyCall: "कॉल करें",
    back: "वापस",
    continue: "सहमत हूँ, शुरू करें",
    crisisTitle: "हम आपको सुरक्षित रखना चाहते हैं",
    directAssistance: "सीधी सहायता",
    availability: "मुफ़्त, गोपनीय सहायता",
    emergencyLabel: "आपातकाल",
  },
  ar: {
    consentTitle: "قبل أن نبدأ",
    consentIntro:
      "هذه المقابلة محادثة صوتية مع مساعد ذكاء اصطناعي. لا تحل محل الطبيب المختص، ولا يمكنها الاستجابة لحالات الطوارئ.",
    recordingConsent:
      "أوافق على تسجيل صوتي وتحويله إلى نص، وعلى حفظ التسجيل والنص ومشاركتهما مع فريق الرعاية الصحية الخاص بي.",
    aiConsent:
      "أفهم أن نظام ذكاء اصطناعي سيطرح عليّ الأسئلة ويُعدّ ملخصاً يراجعه طبيب مختص. يمكنني التوقف في أي وقت.",
    consentRequired: "يُرجى الموافقة على البندين للمتابعة.",
    emergencyNotice: "إذا كنت في خطر الآن، فلا تستخدم هذا التطبيق.",
    emergencyCall: "اتصل بـ",
    back: "رجوع",
    continue: "أوافق، ابدأ",
    crisisTitle: "نريد أن نحافظ على سلامتك",
    directAssistance: "مساعدة مباشرة",
    availability: "دعم مجاني وسري",
    emergencyLabel: "الطوارئ",
  },
  fil: {
    consentTitle: "Bago tayo magsimula",
    consentIntro:
      "Ang intake na ito ay isang pag-uusap gamit ang boses kasama ang isang AI assistant. Hindi nito pinapalitan ang isang clinician, at hindi ito makatutugon sa mga emergency.",
    recordingConsent:
      "Pumapayag ako na ire-record at isasalin sa teksto ang aking boses, at ang recording at teksto ay itatago at ibabahagi sa aking healthcare team.",
    aiConsent:
      "Nauunawaan ko na isang AI system ang magtatanong sa akin at maghahanda ng buod para sa isang clinician na susuri nito. Maaari akong tumigil anumang oras.",
    consentRequired: "Mangyaring pumayag sa dalawang ito upang magpatuloy.",
    emergencyNotice: "Kung ikaw ay nasa panganib ngayon, huwag gamitin ang app na ito.",
    emergencyCall: "Tumawag sa",
    back: "Bumalik",
    continue: "Pumapayag at magsimula",
    crisisTitle: "Nais naming panatilihin kang ligtas",
    directAssistance: "Direktang tulong",
    availability: "Libre at kumpidensyal na suporta",
    emergencyLabel: "Emergency",
  },
};

export const stringsFor = (language: string): IntakeStrings =>
  STRINGS[(language as IntakeLanguage)] ?? STRINGS.en;
