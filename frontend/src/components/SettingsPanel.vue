<template>
  <details class="panel" open>
    <summary>
      <h2>Options and image analysis</h2>
    </summary>
    <div class="options-grid">
      <label><input type="checkbox" :checked=" settings.image.showHough " @change="setImage( 'showHough', $event )"> Show
        edge detection</label>
      <label><input type="checkbox" :checked=" settings.image.showProjectedField "
          @change="setImage( 'showProjectedField', $event )"> Project pitch overlay</label>
      <label><input type="checkbox" :checked=" settings.image.preBlur " @change="setImage( 'preBlur', $event )"> Blur before
        detection</label>
      <label><input type="checkbox" :checked=" settings.image.removeSky " @change="setImage( 'removeSky', $event )"> Remove
        sky</label>
      <label><input type="checkbox" :checked=" settings.image.edgeEnhance " @change="setImage( 'edgeEnhance', $event )">
        Edge enhancement</label>
      <label><input type="checkbox" :checked=" settings.image.closeEdges " @change="setImage( 'closeEdges', $event )"> Close
        edges</label>
      <label>Edge type
        <select :value=" settings.image.edgeType " @change="setImage( 'edgeType', $event )">
          <option>Canny</option>
          <option>Scharr</option>
        </select>
      </label>
      <label>Line type
        <select :value=" settings.image.lineType " @change="setImage( 'lineType', $event )">
          <option>LineSegmentDetector</option>
          <option>Hough</option>
        </select>
      </label>
      <label>Detector profile
        <select :value=" settings.detectorProfile " @change="setValue( 'detectorProfile', $event )">
          <option value="quality">Quality - YOLO26x TensorRT 1280</option>
          <option value="balanced">Balanced - YOLO26m PyTorch 640</option>
          <option value="fast">Fast - YOLO26m PyTorch 320</option>
        </select>
      </label>
      <label>Position smoother
        <select :value=" settings.smoother " @change="setValue( 'smoother', $event )">
          <option>Kalman</option>
          <option>Exponential</option>
        </select>
      </label>
      <label>Crop samples per segment
        <input type="number" min="1" max="50" :value=" settings.cropsPerSegment "
          @change="setValue( 'cropsPerSegment', $event )">
      </label>
      <label>Identification model
        <select :value=" settings.identificationModel " @change="setValue( 'identificationModel', $event )">
          <option>CLIP</option>
          <option>VLM</option>
        </select>
      </label>
    </div>
    <label for="identification-prompt">VLM prompt</label>
    <textarea id="identification-prompt" rows="4" :value=" settings.identificationPrompt "
      @input="setValue( 'identificationPrompt', $event )"></textarea>
    <div class="button-row">
      <button class="secondary" @click="$emit( 'save-options' )">Save options</button>
      <button class="secondary" @click="$emit( 'save-prompt' )">Save prompt</button>
    </div>
  </details>
</template>

<script setup lang="ts">
  import type { ImageOptions, SettingsDraft } from "../types";

  const props = defineProps<{ settings: SettingsDraft }>();
  const emit = defineEmits<{
    "update:settings": [ settings: SettingsDraft ];
    "settings-changed": [];
    "save-options": [];
    "save-prompt": [];
  }>();

  function setImage<K extends keyof ImageOptions>( key: K, event: Event ): void {
    const input = event.currentTarget as HTMLInputElement | HTMLSelectElement;
    const value = input instanceof HTMLInputElement && input.type === "checkbox"
      ? input.checked
      : input.value;
    emit( "update:settings", {
      ...props.settings,
      image: { ...props.settings.image, [ key ]: value },
    } );
    emit( "settings-changed" );
  }

  function setValue<K extends keyof SettingsDraft>( key: K, event: Event ): void {
    const input = event.currentTarget as HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement;
    let value: SettingsDraft[ K ] = input.value as SettingsDraft[ K ];
    if ( key === "cropsPerSegment" ) value = Number( input.value ) as SettingsDraft[ K ];
    emit( "update:settings", { ...props.settings, [ key ]: value } );
    if ( key !== "identificationPrompt" ) emit( "settings-changed" );
  }
</script>
