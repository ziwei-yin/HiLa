import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ComponentPropsWithRef,
  type ReactNode,
} from 'react';
import { useTranslation } from '../lib/language';
import { clamp } from '../lib/metrics';

// Display the accessible descriptions in a single bubble without shifting the plots.
export function ChartFigure({ children, ...props }: ComponentPropsWithRef<'figure'>) {
  const [anchor, show] = useState<HTMLElement | null>(null);
  const [keyboard, setKeyboard] = useState(false);
  const tip = useRef<HTMLDivElement>(null);
  function explain(target: EventTarget, focused = false) {
    const term = target instanceof Element ? target.closest<HTMLElement>('[aria-description]') : null;
    // Keyboard focus stays on the whole row. Include its significance in the same bubble.
    setKeyboard(focused);
    show(
      term ?? (focused && target instanceof Element ? target.querySelector<HTMLElement>('.q-value') : null),
    );
  }

  useLayoutEffect(() => {
    const box = tip.current;
    if (!anchor || !box) return;
    if (!anchor.isConnected) {
      show(null);
      return;
    }
    // React can update a cell's value without replacing the element.
    const mark = keyboard ? anchor.querySelector('.q-value') : null;
    const message = [anchor, mark]
      .map((el) => el?.getAttribute('aria-description'))
      .filter(Boolean)
      .join('\n');
    if (!message) {
      show(null);
      return;
    }
    if (box.textContent !== message) box.textContent = message;
    const frame = box.parentElement!.getBoundingClientRect();
    const bounds = (anchor.querySelector('.row-title') ?? anchor).getBoundingClientRect();
    // In a narrow transfer table the star is on the line below the score.
    const cell = anchor.closest('.contrast td')?.getBoundingClientRect() ?? bounds;
    const centre = bounds.left + bounds.width / 2;
    const left = clamp(centre - box.offsetWidth / 2, frame.left, frame.right - box.offsetWidth);
    const above = cell.top - box.offsetHeight - 9;
    const header = Math.max(
      document.querySelector('.site-nav')?.getBoundingClientRect().bottom ?? 0,
      document.querySelector('.chapter-mobile')?.getBoundingClientRect().bottom ?? 0,
    );
    const below = above < header + 8;
    box.dataset.side = below ? 'below' : 'above';
    box.style.left = left - frame.left + 'px';
    box.style.top = (below ? cell.bottom + 9 : above) - frame.top + 'px';
    box.style.setProperty('--tip-x', centre - left + 'px');
  });

  useEffect(() => {
    if (!anchor) return;
    // A scroll can dispatch after the pointer has already moved to another term.
    // Only dismiss the tooltip that installed this listener.
    const close = () => show((current) => (current === anchor ? null : current));
    const dismiss = (event: KeyboardEvent) => {
      if (event.key === 'Escape') close();
    };
    const outside = (event: PointerEvent) => {
      if (!anchor.contains(event.target as Node)) close();
    };
    window.addEventListener('keydown', dismiss);
    window.addEventListener('pointerdown', outside, true);
    window.addEventListener('resize', close);
    window.addEventListener('scroll', close);
    return () => {
      window.removeEventListener('keydown', dismiss);
      window.removeEventListener('pointerdown', outside, true);
      window.removeEventListener('resize', close);
      window.removeEventListener('scroll', close);
    };
  }, [anchor]);

  return (
    <figure
      {...props}
      onClickCapture={(e) => {
        // A significance mark inside a row button is a readout, not a new selection.
        if (e.target instanceof Element && e.target.closest('button .q-value')) {
          e.stopPropagation();
          explain(e.target);
        }
      }}
      onPointerOver={(e) => {
        if (e.pointerType === 'mouse') explain(e.target);
      }}
      onPointerLeave={(e) => {
        if (e.pointerType === 'mouse') show(null);
      }}
      onClick={(e) => explain(e.target)}
      onFocus={(e) => explain(e.target, e.target.matches(':focus-visible'))}
      onBlur={() => show(null)}
      onChange={() => show(null)}
    >
      {children}
      {anchor && <div className="comparison-tip" ref={tip} role="tooltip" />}
    </figure>
  );
}

// Keys follow the untranslated chart labels. Their order differs across datasets and plots.
type Definition = readonly [string, string];
const tasks: Record<string, Definition> = {
  Finger: [
    'Identify which finger tapped or whether there was no tap.',
    '判断当前是否有敲击，若有，则识别敲击所用的手指。',
  ],
  Key: ['Identify the key pressed (a letter or the space bar).', '识别实际按下的字母键或空格键。'],
  Sequence: [
    'Identify the sequence defined by finger order and tapping rhythm.',
    '识别由手指顺序和敲击节奏共同确定的序列。',
  ],
  Position: ['Identify the position of the tap in the sequence, from first to fifth.', '识别当前敲击在五次敲击中的次序。'],
  'Word position': [
    'Identify the position of a letter within a word. Spaces have no position label.',
    '识别字母在单词中的位置。空格没有位置标签。',
  ],
  'Word top 5': [
    'Is the actual word among the five highest-ranked candidates?',
    '判断实际输入的词是否在前五个候选词中。',
  ],
  'Word & sentence': [
    'Learn the word embedding and identify the sentence being typed.',
    '学习当前词的向量表示，并识别正在输入的句子。',
  ],
};
const definitions: Record<string, Definition> = {
  Significance: [
    'The q-value is the p-value adjusted for multiple comparisons. More stars indicate a smaller q-value. The change in accuracy indicates the size of the effect.',
    'q 值是经多重比较校正后的 p 值。星号越多，q 值越小。效应大小可由准确率的变化衡量。',
  ],
  SD: [
    'Standard deviation describes how spread out the individual results are around the mean.',
    '标准差表示各次结果围绕均值的离散程度。',
  ],
  'Mean ± SEM': [
    'The standard error of the mean (SEM) quantifies the uncertainty in the mean estimated from 14 participants.',
    '均值标准误（SEM）反映根据 14 位参与者的结果估计总体均值时的不确定性。',
  ],
  'Accuracy change (pp)': [
    'A change from 60% to 62% is a gain of 2 percentage points (pp).',
    '例如，准确率从 60% 升至 62%，增幅为 2 个百分点（pp）。',
  ],
  Accuracy: ['The percentage of examples classified correctly.', '预测正确的样本占比。'],
  Recall: [
    'The proportion of examples in this class that the model correctly identifies.',
    '在实际属于该类别的样本中，模型正确识别的比例。',
  ],
  Precision: [
    'The proportion of examples assigned to this class that actually belong to it.',
    '在模型判为该类别的样本中，实际属于该类别的比例。',
  ],
  'False positive rate': [
    'The proportion of examples from other classes that the model incorrectly assigns to this class.',
    '在实际不属于该类别的样本中，模型误判为该类别的比例。',
  ],
  Specificity: [
    'The proportion of examples from other classes that the model correctly excludes from this class.',
    '在实际不属于该类别的样本中，模型也判为其他类别的比例。',
  ],
  'Adapter only': [
    'Update the input adapter for the new participant and keep the rest of the model fixed.',
    '仅训练新参与者的输入适配器，其余参数保持不变。',
  ],
  'Full fine-tuning': [
    'Update all model parameters using the new participant’s examples.',
    '用新参与者的数据更新整个网络的参数。',
  ],
  'Gain over target only': [
    'For each participant, the gain is the accuracy of the selected model minus that of the target-only model.',
    '对每位参与者，增益为所选模型的准确率减去仅训练主任务时的准确率。',
  ],
  'Normalised MI': [
    'For each feature, we divide its mutual information with the label by the entropy of the label. We then average these ratios within each branch.',
    '将每个特征与标签的互信息除以标签熵，再对同一分支内的所有特征取平均。数值越大，该分支保留的标签信息越多。',
  ],
  'Linear probe': [
    'With the trained encoder held fixed, a linear classifier predicts the label from the features of a single branch.',
    '固定已训练好的编码器，仅用一个分支的特征训练线性分类器，评估能否从该分支解码指定标签。',
  ],
  'β-VAE': [
    'For each batch of 64 window pairs, a classifier identifies which factor was held constant within each pair (finger, sequence or tap position). Its accuracy is the β-VAE score.',
    '每组包含 64 对脑磁图窗口。每对窗口中有一个因素保持不变，其余两个因素不同。分类器判断该组固定的是手指、序列还是敲击位置，分类准确率即为 β-VAE 得分。',
  ],
  'Pearson r': [
    'Pearson’s r measures the linear correlation between the two tasks’ sensitivity values across channels. Values near 1 indicate a strong positive correlation.',
    '皮尔逊相关系数衡量两个任务的通道敏感度分布之间的线性相关程度。数值越接近 1，正相关越强。',
  ],
  'Cosine similarity': [
    'Cosine similarity compares the directions of two sensitivity vectors. Values closer to 1 indicate closer alignment.',
    '余弦相似度是两个敏感度向量夹角的余弦值。数值越接近 1，两个向量的方向越一致。',
  ],
  Total: [
    'Sensitivity of the total training loss to changes in the input signal.',
    '训练总损失对输入信号变化的敏感程度。',
  ],
  Field: [
    'Colours between sensors are interpolated from the surrounding measurements.',
    '传感器之间的数值由邻近传感器的测量值插值得到。',
  ],
  Sensors: ['Show a separate value at each sensor location.', '按传感器的实际位置逐点展示数值。'],
  RMS: [
    'Root mean square summarises the magnitude of the features at each time point.',
    '均方根反映每个时间点特征的整体强度。',
  ],
  'Posterior means (μ)': [
    'At inference, each branch receives the posterior means of its latent features.',
    '推理时，各分支接收相应潜在特征的后验均值。',
  ],
  'Press aligned': [
    'The label interval runs from 400 ms before to 100 ms after the recorded button press. Zero marks the start of the window that overlaps this interval most.',
    '敲击的标注区间从实际按键前 400 毫秒到按键后 100 毫秒。图中 0 毫秒表示与该区间重叠最多的窗口的起点。',
  ],
  'Full trial': [
    'Follow the entire sequence from the start of the first recorded window.',
    '从第一个记录窗口开始，查看整段敲击过程。',
  ],
  Model: [
    'The mean probability assigned to each class at the selected time point.',
    '模型在所选时刻对各类别的平均预测概率。',
  ],
  Observed: [
    'The proportion of trials in which each class occurred at the selected time point.',
    '在所选时刻，各类别实际出现的试次占全部试次的比例。',
  ],
  'All branches': [
    'Read the features for finger, sequence and position together.',
    '同时使用手指、序列和位置三个分支的特征。',
  ],
  'Finger only': [
    'Use just the primary branch of the same trained model.',
    '只使用同一个模型中负责识别手指的主任务分支。',
  ],
};

const thresholds = '* q < 0.05\u2003** q < 0.01\u2003*** q < 0.001';
export function labelProps(name: string, zh: boolean, custom?: string) {
  const task =
    tasks[name === 'Tap number' ? 'Position' : name === 'Position in word' ? 'Word position' : name];
  const primary = name === 'Finger' || name === 'Key';
  const role = primary ? (zh ? '主任务' : 'Primary task') : zh ? '辅助任务' : 'Auxiliary task';
  const description = task
    ? role + (zh ? '。' : '. ') + (custom ?? task[+zh])
    : (custom ?? definitions[name]?.[+zh]);
  return {
    'data-task': task ? (primary ? 'primary' : 'auxiliary') : undefined,
    'aria-description':
      name === 'Significance'
        ? description +
          '\n' +
          thresholds +
          (zh
            ? '\nns 表示未达显著水平，— 表示未做比较。'
            : '\nns means non-significant. A dash means no test.')
        : description,
  };
}

export function Term({
  name,
  children,
  description,
}: {
  name: string;
  children?: ReactNode;
  description?: string;
}) {
  const { zh, tr } = useTranslation();
  return (
    <button type="button" className="chart-term" {...labelProps(name, zh, description)}>
      {children ?? (name === 'Significance' ? (zh ? '显著性' : 'Sig.') : tr(name))}
    </button>
  );
}

// Test the unrounded value. A reference or untested comparison has no significance level.
export function Significance({
  value,
  embedded = false,
  className = '',
}: {
  value: number | null;
  embedded?: boolean;
  className?: string;
}) {
  const { zh } = useTranslation();
  if (value == null) {
    return (
      <span className={className} aria-label={zh ? '未做比较' : 'No comparison'}>
        —
      </span>
    );
  }
  const mark = value < 0.001 ? '***' : value < 0.01 ? '**' : value < 0.05 ? '*' : 'ns';
  const result =
    value < 0.05
      ? zh
        ? '差异显著'
        : 'Significant difference'
      : zh
        ? '差异未达显著水平'
        : 'Not statistically significant';
  const message = result + (zh ? '，' : ', ') + 'q = ' + Number(value.toPrecision(10));
  const props = {
    className: 'q-value ' + className,
    'data-significant': value < 0.05,
    'aria-label': message,
    'aria-description': message + '\n' + definitions.Significance[+zh] + '\n' + thresholds,
  };
  // A row already has its own button, so use a non-interactive mark within it.
  return embedded ? (
    <span role="img" {...props}>
      {mark}
    </span>
  ) : (
    <button type="button" {...props}>
      {mark}
    </button>
  );
}
