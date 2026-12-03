// Style panel controls: each [data-k] field edits one dotted path of an item's style, e.g. "gradient.stops.2".

export const getPath = (obj, path) => path.split(".").reduce((o, k) => o?.[k], obj);

export function setPath(obj, path, value) {
  const [head, ...rest] = path.split(".");
  const next = rest.length ? setPath(obj[head] || (/^\d+$/.test(rest[0]) ? [] : {}), rest.join("."), value) : value;
  if (Array.isArray(obj)) return Object.assign([...obj], { [head]: next }); // gradient.stops.N keeps a list
  return { ...obj, [head]: next };
}

// picking a gradient colour switches the fill to the gradient, picking the plain colour switches it back
export const fillFor = (k) => (k.startsWith("gradient.") ? "gradient" : k === "color" ? "solid" : null);

// put style's value into field; a checkbox missing from the style (fit, in lists saved before it) counts as on
export function showField(field, style) {
  const v = style ? getPath(style, field.dataset.k) : undefined;
  if (field.type === "checkbox") field.checked = v !== false;
  else if (v !== undefined && document.activeElement !== field) field.value = v;
}
