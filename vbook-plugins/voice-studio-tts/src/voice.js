// Modified in 2026 by baobinhday/voice-studio from phineas-pta/my-vbook-ext (MIT). See ../LICENSE.
/**
 * get voices list + languages
 * @returns {{id: String, name: String, language: String}[]}
 */
function execute() {
	let res = fetch(OPENAI_API_URL + "/audio/voices", {
		method: "GET",
		headers: { "Authorization": "Bearer " + OPENAI_API_KEY },
		queries: { model: OPENAI_API_MODEL },
	});
	if (!res.ok) return Response.error("error in voice.js: HTTP " + res.status);

	let arr = [], tmp = res.json().voices;
	if (tmp.length > 0) {
		for (let i of tmp) {
			// Voice Studio returns voice objects, other servers return plain names
			let isText = typeof i === "string";
			arr.push({
				id: isText ? i : i.id,
				name: isText ? i : (i.name || i.id),
				language: "vi-VN"
			});
		}
	} else {
		arr.push({
			id: "",
			name: (OPENAI_API_MODEL + " default voice").trim(),
			language: "vi-VN"
		});
	}

	return Response.success(arr);
}
