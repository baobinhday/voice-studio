// Modified in 2026 by baobinhday/voice-studio from phineas-pta/my-vbook-ext (MIT). See ../LICENSE.
load("vietnamese-processor.js");

/**
 * voice synthesis
 * @see https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create
 * @param {string} text
 * @param {string} voiceId
 * @returns {string} base64-encoded audio
 */
function execute(text, voiceId) {
	let req_body = {
		model: OPENAI_API_MODEL,
		voice: voiceId,
		response_format: AUDIO_FORMAT,
		save_history: false,
		input: VI_PROCESSOR === "true" ? processVietnameseText(text) : text
	};

	let res = fetch(OPENAI_API_URL + "/audio/speech", {
		method: "POST",
		headers: {
			"Content-Type": "application/json",
			"Authorization": "Bearer " + OPENAI_API_KEY
		},
		body: JSON.stringify(req_body),
		timeout: 300000,
	});

	if (!res.ok) {
		return Response.error("error in tts.js: HTTP " + res.status);
	} else {
		return Response.success(res.base64());
	}
}
