// Build and browser renders must use the same security policy and typography.
export const diagramOptions = {
  startOnLoad:false,
  securityLevel:'strict',
  theme:'base',
  themeVariables:{
    fontFamily:'system-ui, sans-serif',
    primaryColor:'#edf4de', primaryTextColor:'#173f33', primaryBorderColor:'#8ba56b',
    lineColor:'#66854c', secondaryColor:'#f7f9ef', tertiaryColor:'#e5eed4',
  },
  flowchart:{htmlLabels:true, useMaxWidth:true},
};

export function needsDiagramLayout(pre) {
  if (!pre.querySelector('svg')) return true;
  // System fonts vary. If a label wraps differently on this device, let
  // Mermaid measure it here instead of clipping the pre-rendered text.
  for (const label of pre.querySelectorAll('foreignObject')) {
    const text = label.firstElementChild;
    if (text && (text.scrollHeight > Math.ceil(label.height.baseVal.value) ||
        text.scrollWidth > Math.ceil(label.width.baseVal.value))) return true;
  }
  return false;
}
