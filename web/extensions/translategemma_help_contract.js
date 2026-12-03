export const NODE_NAME = "TranslateGemma";

export const LABEL_FALLBACKS = Object.freeze({
	max_new_tokens: "max_new_tokens (0 = auto)",
	max_input_tokens: "max_input_tokens (0 = auto)",
});

export function isTranslateGemmaNode(node) {
	const nodeName =
		node?.comfyClass ??
		node?.constructor?.nodeData?.name ??
		node?.type ??
		"";
	return nodeName === NODE_NAME;
}

export function applyWidgetLabelFallbacks(node) {
	if (!Array.isArray(node?.widgets)) return 0;

	let changed = 0;
	for (const widget of node.widgets) {
		if (!widget || !Object.hasOwn(LABEL_FALLBACKS, widget.name)) continue;
		if (widget.label && widget.label !== widget.name) continue;

		const options = widget.options;
		const optionLabel = options?.label;
		const label = optionLabel && optionLabel !== widget.name
			? optionLabel
			: LABEL_FALLBACKS[widget.name];
		widget.label = label;
		if (options && optionLabel !== label) {
			// Never reassign widget.options here. Its setter can re-derive
			// visibility from computed hidden and advanced flags copied by a spread.
			options.label = label;
		}
		changed += 1;
	}

	return changed;
}
