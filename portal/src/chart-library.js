// Only the four chart types used in the teaching instruments are shipped.
import {init, use} from 'echarts/core';
import {BarChart, HeatmapChart, LineChart, ScatterChart} from 'echarts/charts';
import {
  AriaComponent, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent, VisualMapComponent,
} from 'echarts/components';
import {LabelLayout, LegacyGridContainLabel} from 'echarts/features';
import {SVGRenderer} from 'echarts/renderers';

use([
  SVGRenderer, BarChart, HeatmapChart, LineChart, ScatterChart, AriaComponent, GridComponent,
  LegendComponent, MarkLineComponent, TooltipComponent, VisualMapComponent, LabelLayout, LegacyGridContainLabel,
]);

export {init};
