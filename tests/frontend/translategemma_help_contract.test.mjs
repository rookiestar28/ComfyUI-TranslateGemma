import assert from "node:assert/strict";
import test from "node:test";

import {
	LABEL_FALLBACKS,
	applyWidgetLabelFallbacks,
	isTranslateGemmaNode,
} from "../../web/extensions/translategemma_help_contract.js";

function legacyNode() {
	return {
		comfyClass: "TranslateGemma",
		widgets: [
			{
				name: "max_new_tokens",
				value: 512,
				label: "max_new_tokens",
				options: { min: 0, max: 8192, step: 1, label: "max_new_tokens" },
			},
			{
				name: "max_input_tokens",
				value: 2048,
				options: { min: 0, max: 32768, step: 1 },
			},
			{ name: "device", value: "default", options: { values: ["default", "cpu"] } },
		],
	};
}

test("recognizes only the TranslateGemma node identity variants", () => {
	assert.equal(isTranslateGemmaNode({ comfyClass: "TranslateGemma" }), true);
	assert.equal(
		isTranslateGemmaNode({ constructor: { nodeData: { name: "TranslateGemma" } } }),
		true
	);
	assert.equal(isTranslateGemmaNode({ type: "TranslateGemma" }), true);
	assert.equal(isTranslateGemmaNode({ comfyClass: "OtherNode" }), false);
	assert.equal(isTranslateGemmaNode(null), false);
});

for (const frontendVersion of ["1.43.18", "1.48.7"]) {
	test(`repairs raw legacy labels without changing workflow data on ${frontendVersion}`, () => {
		const node = legacyNode();
		const names = node.widgets.map((widget) => widget.name);
		const values = node.widgets.map((widget) => widget.value);
		const unrelatedOptions = structuredClone(node.widgets[2].options);

		assert.equal(applyWidgetLabelFallbacks(node), 2);
		assert.equal(node.widgets[0].label, LABEL_FALLBACKS.max_new_tokens);
		assert.equal(node.widgets[0].options.label, LABEL_FALLBACKS.max_new_tokens);
		assert.equal(node.widgets[1].label, LABEL_FALLBACKS.max_input_tokens);
		assert.equal(node.widgets[1].options.label, LABEL_FALLBACKS.max_input_tokens);
		assert.deepEqual(node.widgets.map((widget) => widget.name), names);
		assert.deepEqual(node.widgets.map((widget) => widget.value), values);
		assert.deepEqual(node.widgets[2].options, unrelatedOptions);
		assert.equal(node.widgets[0].options.max, 8192);
		assert.equal(node.widgets[1].options.max, 32768);
	});
}

test("is idempotent when the frontend already resolved backend labels", () => {
	const node = legacyNode();
	node.widgets[0].label = LABEL_FALLBACKS.max_new_tokens;
	node.widgets[0].options.label = LABEL_FALLBACKS.max_new_tokens;
	node.widgets[1].label = LABEL_FALLBACKS.max_input_tokens;
	node.widgets[1].options.label = LABEL_FALLBACKS.max_input_tokens;

	const before = structuredClone(node);
	assert.equal(applyWidgetLabelFallbacks(node), 0);
	assert.equal(applyWidgetLabelFallbacks(node), 0);
	assert.deepEqual(node, before);
	assert.equal(node.widgets[0].label.match(/0 = auto/g).length, 1);
	assert.equal(node.widgets[1].label.match(/0 = auto/g).length, 1);
});

test("repairs a raw label without reassigning options or changing visibility", () => {
	const widget = legacyNode().widgets[0];
	const options = { ...widget.options, hidden: true, advanced: true, canvasOnly: false };
	let currentOptions = options;
	let setterCalls = 0;
	Object.defineProperty(widget, "options", {
		get: () => currentOptions,
		set: (replacement) => {
			setterCalls += 1;
			currentOptions = replacement;
		},
	});

	assert.equal(applyWidgetLabelFallbacks({ widgets: [widget] }), 1);
	assert.equal(setterCalls, 0);
	assert.strictEqual(widget.options, options);
	assert.deepEqual(options, {
		min: 0,
		max: 8192,
		step: 1,
		label: LABEL_FALLBACKS.max_new_tokens,
		hidden: true,
		advanced: true,
		canvasOnly: false,
	});
	assert.equal(widget.label, LABEL_FALLBACKS.max_new_tokens);
	assert.equal(widget.name, "max_new_tokens");
	assert.equal(widget.value, 512);
});

test("does not write an already resolved backend label or its raw or absent options", () => {
	const name = "max_new_tokens";
	const label = LABEL_FALLBACKS[name];
	for (const options of [Object.freeze({ label: name }), undefined]) {
		const widget = Object.freeze({ name, label, options });
		assert.equal(applyWidgetLabelFallbacks({ widgets: [widget] }), 0);
		assert.strictEqual(widget.options, options);
	}
});

test("promotes a resolved options label without rewriting options for a resolved widget", () => {
	const node = legacyNode();
	node.widgets[0].options.label = LABEL_FALLBACKS.max_new_tokens;
	node.widgets[1].label = LABEL_FALLBACKS.max_input_tokens;
	node.widgets[1].options.label = "max_input_tokens";

	assert.equal(applyWidgetLabelFallbacks(node), 1);
	assert.equal(node.widgets[0].options.label, LABEL_FALLBACKS.max_new_tokens);
	assert.equal(node.widgets[1].options.label, "max_input_tokens");
	for (const widget of node.widgets.slice(0, 2)) {
		assert.equal(widget.label, LABEL_FALLBACKS[widget.name]);
		assert.equal(widget.label.match(/0 = auto/g).length, 1);
	}
});

test("preserves meaningful backend or localized labels", () => {
	const node = legacyNode();
	node.widgets[0].label = "Output budget (automatic at zero)";
	node.widgets[0].options.label = "Output budget (automatic at zero)";
	node.widgets[1].label = "輸入權杖上限（0 為自動）";
	node.widgets[1].options.label = "輸入權杖上限（0 為自動）";

	assert.equal(applyWidgetLabelFallbacks(node), 0);
	assert.equal(node.widgets[0].label, "Output budget (automatic at zero)");
	assert.equal(node.widgets[0].options.label, "Output budget (automatic at zero)");
	assert.equal(node.widgets[1].label, "輸入權杖上限（0 為自動）");
	assert.equal(node.widgets[1].options.label, "輸入權杖上限（0 為自動）");
});

test("promotes a meaningful options label and leaves a localized widget label alone", () => {
	const node = legacyNode();
	node.widgets[0].options.label = "Output budget (automatic at zero)";
	node.widgets[1].label = "輸入權杖上限（0 為自動）";
	node.widgets[1].options.label = "max_input_tokens";

	assert.equal(applyWidgetLabelFallbacks(node), 1);
	assert.equal(node.widgets[0].label, "Output budget (automatic at zero)");
	assert.equal(node.widgets[0].options.label, "Output budget (automatic at zero)");
	assert.equal(node.widgets[1].label, "輸入權杖上限（0 為自動）");
	assert.equal(node.widgets[1].options.label, "max_input_tokens");
});

test("does not copy malicious backend metadata into labels or a DOM surface", () => {
	const attack = '<img data-tg-xss src=x onerror="globalThis.__tgXss=1">';
	const node = legacyNode();
	node.constructor = {
		nodeData: {
			name: "TranslateGemma",
			description: attack,
			input: { required: { max_new_tokens: ["INT", { tooltip: attack }] } },
		},
	};

	assert.equal(applyWidgetLabelFallbacks(node), 2);
	assert.equal(node.widgets[0].label, LABEL_FALLBACKS.max_new_tokens);
	assert.equal(node.widgets[0].label.includes("<"), false);
	assert.equal(typeof globalThis.__tgXss, "undefined");
});
