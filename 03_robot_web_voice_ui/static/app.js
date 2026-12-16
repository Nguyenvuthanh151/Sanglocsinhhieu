const $ = (sel) => document.querySelector(sel);
const form = $('#vitalForm');
const robot = $('#robot');
const robotBubble = $('#robotBubble');
const resultBadge = $('#resultBadge');
const resultText = $('#resultText');
const metricList = $('#metricList');
const chatLog = $('#chatLog');
const chatInput = $('#chatInput');
const statusPill = $('#statusPill');

let lastResult = null;
let chatHistory = [];
let lastSpokenText = '';

const labels = {
  heart_rate: 'Nhịp tim',
  blood_pressure: 'Huyết áp',
  oxygen_saturation: 'SpO₂',
  respiratory_rate: 'Nhịp thở',
  temperature: 'Nhiệt độ'
};
const units = {
  heart_rate: 'bpm',
  blood_pressure: 'mmHg',
  oxygen_saturation: '%',
  respiratory_rate: 'lần/phút',
  temperature: '°C'
};

function setMood(mood) {
  robot.className = `robot ${mood || 'happy'}`;
}

function addMsg(role, text) {
  const node = document.createElement('div');
  node.className = `msg ${role === 'user' ? 'user' : 'bot'}`;
  node.textContent = text;
  chatLog.appendChild(node);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function getVietnameseVoice() {
  if (!('speechSynthesis' in window)) return null;
  const voices = window.speechSynthesis.getVoices();
  return voices.find(v => (v.lang || '').toLowerCase() === 'vi-vn')
    || voices.find(v => (v.lang || '').toLowerCase().startsWith('vi'))
    || voices.find(v => /vietnam|tiếng việt|vietnamese/i.test(v.name || ''))
    || null;
}

function speak(text) {
  if (!('speechSynthesis' in window)) {
    addMsg('bot', 'Trình duyệt này chưa hỗ trợ đọc văn bản. Hãy dùng Chrome hoặc Edge.');
    return;
  }
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  const viVoice = getVietnameseVoice();
  utter.lang = 'vi-VN';
  utter.rate = 0.92;
  utter.pitch = 1.02;
  utter.volume = 1;
  if (viVoice) {
    utter.voice = viVoice;
  } else {
    addMsg('bot', 'Máy chưa có giọng đọc tiếng Việt. Robot vẫn đặt ngôn ngữ vi-VN, nhưng trình duyệt có thể đọc bằng giọng mặc định.');
  }
  window.speechSynthesis.speak(utter);
}

if ('speechSynthesis' in window) {
  window.speechSynthesis.onvoiceschanged = () => getVietnameseVoice();
}

async function checkStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    if (data.ollama_available) {
      statusPill.textContent = `Ollama: ${data.ollama_model}`;
      statusPill.className = 'status-pill online';
    } else {
      statusPill.textContent = 'Ollama offline';
      statusPill.className = 'status-pill offline';
    }
  } catch {
    statusPill.textContent = 'Lỗi kết nối';
    statusPill.className = 'status-pill offline';
  }
}

function payloadFromForm() {
  const fd = new FormData(form);
  return Object.fromEntries([...fd.entries()].map(([k, v]) => [k, v.trim()]));
}

function renderResult(data) {
  lastResult = data;
  setMood(data.robot_mood || 'neutral');
  resultBadge.className = `result-badge ${data.robot_mood || 'neutral'}`;

  if (!data.valid) {
    resultBadge.textContent = 'Cần đo lại';
    resultText.textContent = data.message || 'Dữ liệu chưa hợp lệ.';
    robotBubble.textContent = 'Tôi phát hiện dữ liệu có thể sai hoặc chưa đủ. Vui lòng kiểm tra lại cảm biến trước khi kết luận.';
    metricList.innerHTML = (data.abnormal_reasons || []).map(r => `<div class="metric"><span>${r}</span></div>`).join('');
    lastSpokenText = `${resultBadge.textContent}. ${resultText.textContent}`;
    return;
  }

  resultBadge.textContent = data.screening_result;
  const clusterInfo = `Cụm K-Means: ${data.cluster} - ${data.cluster_label}.`;
  const anomalyInfo = data.anomaly ? 'Isolation Forest: phát hiện bất thường.' : 'Isolation Forest: chưa phát hiện bất thường.';
  const reasons = (data.abnormal_reasons && data.abnormal_reasons.length)
    ? data.abnormal_reasons.join(' ')
    : 'Các chỉ số chưa vượt ngưỡng tham chiếu rõ ràng.';
  resultText.textContent = `${clusterInfo} ${anomalyInfo} ${reasons}`;
  robotBubble.textContent = `Kết quả sơ bộ: ${data.screening_result}. Kết luận cuối cùng cần bác sĩ xác nhận.`;

  metricList.innerHTML = Object.entries(data.features || {}).map(([k, v]) => {
    return `<div class="metric"><span>${labels[k] || k}</span><b>${Number(v).toFixed(1)} ${units[k] || ''}</b></div>`;
  }).join('') +
  `<div class="metric"><span>Số chỉ số vượt ngưỡng</span><b>${data.abnormal_count}</b></div>` +
  `<div class="metric"><span>Điểm nguy cơ minh họa</span><b>${data.risk_score}</b></div>`;

  lastSpokenText = `${data.screening_result}. ${resultText.textContent} Kết quả này chỉ là sàng lọc sơ bộ.`;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  resultBadge.textContent = 'Đang xử lý...';
  resultBadge.className = 'result-badge neutral';
  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payloadFromForm())
    });
    const data = await res.json();
    renderResult(data);
    addMsg('bot', robotBubble.textContent);
  } catch (err) {
    resultBadge.textContent = 'Lỗi';
    resultText.textContent = 'Không gọi được backend. Hãy kiểm tra Flask server.';
    setMood('alert');
  }
});

$('#fillDemo').addEventListener('click', () => {
  const demo = {
    heart_rate: 96,
    blood_pressure: 100,
    oxygen_saturation: 97,
    respiratory_rate: 32,
    temperature: 37.2
  };
  for (const [k, v] of Object.entries(demo)) {
    form.elements[k].value = v;
  }
});

async function sendChat() {
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = '';
  addMsg('user', text);
  chatHistory.push({role: 'user', content: text});
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: text, history: chatHistory, last_result: lastResult})
    });
    const data = await res.json();
    addMsg('bot', data.reply);
    chatHistory.push({role: 'assistant', content: data.reply});
    robotBubble.textContent = data.reply;
    lastSpokenText = data.reply;
  } catch {
    const fallback = 'Không gọi được backend chat. Bạn vẫn có thể nhập chỉ số để sàng lọc.';
    addMsg('bot', fallback);
    lastSpokenText = fallback;
  }
}

$('#sendBtn').addEventListener('click', sendChat);
chatInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') sendChat(); });
$('#speakBtn').addEventListener('click', () => speak(lastSpokenText || robotBubble.textContent));

$('#micBtn').addEventListener('click', () => {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    addMsg('bot', 'Trình duyệt này chưa hỗ trợ nhận dạng giọng nói Web Speech API. Hãy dùng Chrome/Edge hoặc nhập bằng bàn phím.');
    return;
  }
  const rec = new SpeechRecognition();
  rec.lang = 'vi-VN';
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  rec.onstart = () => { robotBubble.textContent = 'Tôi đang nghe...'; setMood('concerned'); };
  rec.onerror = () => { robotBubble.textContent = 'Tôi chưa nghe rõ. Vui lòng thử lại hoặc nhập bằng bàn phím.'; setMood(lastResult?.robot_mood || 'happy'); };
  rec.onresult = (event) => {
    const text = event.results[0][0].transcript;
    chatInput.value = text;
    sendChat();
    setMood(lastResult?.robot_mood || 'happy');
  };
  rec.start();
});

checkStatus();
