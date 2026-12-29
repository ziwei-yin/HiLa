import { useState } from 'react';
import scores from '../data/crossOrder.json';
import { useTranslation } from '../lib/language';
import { ink, mean } from '../lib/metrics';
import { ChartFigure, Significance, Term } from './ChartHelp';
import { ParticipantWheel } from './ParticipantWheel';

const tests = [
  {
    data: scores.finger,
    name: ['Finger across orders', '跨顺序手指识别'],
    help: [
      'A prediction is correct if it matches the finger that tapped in the test sequence.',
      '当预测的手指与测试序列中实际敲击的手指一致时，记为识别正确。',
    ],
  },
  {
    data: scores.position,
    name: ['Training position match', '原位置匹配'],
    help: [
      'Suppose the third tap changes from the ring finger to the index finger. Predicting the ring finger counts as a position match. Predicting the index finger correctly identifies the finger.',
      '假设第三次敲击在训练时由无名指完成，在测试时改用食指。预测为无名指记作原位置匹配，预测为食指记作手指识别正确。',
    ],
  },
  {
    data: scores.within,
    name: ['Finger within order', '同顺序手指识别'],
    help: [
      'Training and test trials come from the same participant and follow the same finger order.',
      '训练集与测试集采用同一位参与者按相同顺序完成的不同试次。',
    ],
  },
  {
    data: scores.participant,
    name: ['Finger across participants', '跨参与者手指识别'],
    help: [
      'The linear decoder trains on the representations of 13 participants and predicts fingers for the remaining participant.',
      '用 13 位参与者的特征训练线性解码器，在第 14 位参与者上测试手指识别准确率。',
    ],
  },
];

export function CrossOrder() {
  const { tr, zh } = useTranslation();
  const [selection, select] = useState(0);
  const score = (values: number[]) => (selection ? values[selection - 1] : mean(values));
  const title = zh ? '跨顺序手指解码' : 'Finger decoding across orders';
  return (
    <>
      <h3 id="cross-order">{title}</h3>
      <p>
        {zh
          ? '当同一根手指在序列中的位置改变时，手指分支能否比共享表示更好地保留手指信息？我们分别对两种表示做主成分分析，保留前 48 个主成分。对每位参与者，先用一种顺序的试次训练线性解码器，在另一种顺序的试次上测试，再交换训练集和测试集。'
          : 'When a finger changes position in a sequence, is its identity easier to decode from the finger branch or from the shared representation? We retained the first 48 principal components of each representation. For each participant, we trained a linear decoder on one finger order and tested it on the other, then reversed the direction of transfer.'}
      </p>
      <ChartFigure className="cross-order">
        <table aria-label={title}>
          <thead>
            <tr>
              <th scope="col">{tr('Condition')}</th>
              <th aria-hidden="true" className="order-scale">
                <div>
                  {[0, 20, 40, 60, 80, 100].map((tick) => (
                    <span key={tick}>{tick}%</span>
                  ))}
                </div>
              </th>
              <th scope="col">
                <i className="dot" style={{ background: ink[1] }} />
                <Term
                  name="Shared"
                  description={
                    zh
                      ? '解码器读取三个任务共用的特征。'
                      : 'The decoder reads the features shared by all three tasks.'
                  }
                />
              </th>
              <th scope="col">
                <i className="dot" style={{ background: ink[2] }} />
                <Term
                  name="Split"
                  description={
                    zh
                      ? '解码器仅使用手指分支的特征。'
                      : 'The decoder reads only the finger branch of the split model.'
                  }
                />
              </th>
              <th scope="col">{!selection && <Term name="Significance" />}</th>
            </tr>
          </thead>
          <tbody>
            {tests.map(({ name, help, data }) => {
              const shared = score(data.shared);
              const split = score(data.split);
              return (
                <tr key={name[0]}>
                  <th scope="row">
                    <Term name={name[0]} description={help[+zh]}>
                      {name[+zh]}
                    </Term>
                  </th>
                  <td aria-hidden="true" className="order-scale">
                    <div>
                      <i style={{ width: shared + '%', background: ink[1] }} />
                      <i style={{ width: split + '%', background: ink[2] }} />
                    </div>
                  </td>
                  <td>{shared.toFixed(1)}%</td>
                  <td>{split.toFixed(1)}%</td>
                  <td>{!selection && <Significance value={data.q} />}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <ParticipantWheel
          kind="curve"
          count={scores.finger.shared.length + 1}
          index={selection}
          change={select}
        />
        <figcaption>
          {zh
            ? '前两行仅统计两种顺序中由不同手指完成的敲击。第一行表示预测手指与实际手指相符的比例，第二行表示预测手指与训练顺序中同一位置的手指相符的比例。后两行为对照实验。'
            : 'The first two rows include only positions where the finger changed between orders. The first row gives the proportion of predictions matching the actual finger. The second gives the proportion matching the finger at that position in the training order. The last two rows show control tests.'}
        </figcaption>
      </ChartFigure>
      <p className="reading">
        {zh
          ? '在 14 位参与者中，分支模型的平均跨顺序手指识别准确率高于共享模型（48.3% 与 36.8%），原位置匹配率则较低（26.9% 与 34.0%）。这表明顺序改变后，分支模型较少依赖手指原来的位置。两种模型在跨参与者测试中的准确率相近。'
          : 'Across 14 participants, mean cross-order finger accuracy was higher for the split model than for the shared model (48.3% vs 36.8%). Predictions matched the original position less often (26.9% vs 34.0%), suggesting less reliance on the training order. The two models achieved similar accuracy in the cross-participant test.'}
      </p>
    </>
  );
}
