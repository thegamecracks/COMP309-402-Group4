import type { JSX } from '@solidjs/web';

interface FieldProps {
  label: string;
  children: JSX.Element;
}

/** The label + control row every input in the panel uses. */
const Field = (props: FieldProps) => (
  // biome-ignore lint/a11y/noLabelWithoutControl: children is the control (the range input or select)
  <label class="flex items-center justify-between gap-2 text-sm">
    <span>{props.label}</span>
    {props.children}
  </label>
);

export default Field;
