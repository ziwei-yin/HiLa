import { useTranslation } from '../lib/language';
import { ids } from '../lib/metrics';

// A static line engraving of the cover's three bundles, kept out of the text column.
function Filaments() {
  return (
    <svg aria-hidden="true" className="reader-art" viewBox="0 0 460 172" fill="none" strokeWidth=".7">
      {ids(32).map((i) => (
        <g key={i}>
          <path
            stroke="var(--teal)"
            d={`M0 ${84 + i * 2} C165 ${105 - i * 4} 300 ${200 + i * 2} 460 ${-58 + i * 2}`}
          />
          <path
            stroke="var(--violet)"
            d={`M0 ${50 + i} C215 ${177 - i * 3} 292 ${-77 + i * 2} 460 ${74 + i * 2}`}
          />
          <path
            stroke="var(--teal)"
            d={`M0 ${130 - i} C193 ${188 - i * 2} 306 ${-98 - i * 2} 460 ${30 + i * 2}`}
          />
        </g>
      ))}
    </svg>
  );
}

export function ReaderHeader({ model }: { model: boolean }) {
  const { zh } = useTranslation();
  return (
    <header className="reader-header">
      <Filaments />
      <h1>{model ? (zh ? '模型与结果' : 'Model & Results') : zh ? '分析' : 'Analysis'}</h1>
      <p>
        {model
          ? zh
            ? '在两种敲击顺序中，无名指分别完成第三次和第四次敲击。仅凭 500 毫秒的脑磁图（MEG）信号，模型能否识别出敲击所用的手指？训练时同时预测敲击位置和序列，能否提高识别准确率？'
            : 'The ring finger taps third in one sequence and fourth in another. Can a model identify the finger from a 500 ms segment of magnetoencephalography (MEG) data? Does accuracy improve if the model also learns to predict tap position and sequence identity?'
          : zh
            ? '两个模型的准确率相近，所学到的动作特征是否也相似？我们先分析打字实验中的按键误判，再利用手指敲击数据，考察模型对新参与者和新序列的泛化能力，以及各分支保留的信息。'
            : 'Models with similar accuracy may represent the same movement differently. We first examine errors in keystroke decoding. We then use the tapping experiment to assess generalisation to new participants and sequences and to identify what each branch represents.'}
      </p>
    </header>
  );
}
