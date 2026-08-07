/*
 * Copyright 2023-present the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.springframework.ai.stabilityai;

import java.util.List;

import io.micrometer.observation.tck.TestObservationRegistry;
import io.micrometer.observation.tck.TestObservationRegistryAssert;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import org.springframework.ai.image.ImagePrompt;
import org.springframework.ai.image.ImageResponse;
import org.springframework.ai.image.observation.DefaultImageModelObservationConvention;
import org.springframework.ai.image.observation.ImageModelObservationDocumentation.HighCardinalityKeyNames;
import org.springframework.ai.image.observation.ImageModelObservationDocumentation.LowCardinalityKeyNames;
import org.springframework.ai.observation.conventions.AiOperationType;
import org.springframework.ai.observation.conventions.AiProvider;
import org.springframework.ai.stabilityai.api.StabilityAiApi;
import org.springframework.ai.stabilityai.api.StabilityAiImageOptions;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Unit tests for observation instrumentation in {@link StabilityAiImageModel}.
 */
class StabilityAiImageModelObservationTests {

	private static final String MODEL_NAME = "stable-diffusion-v1-6";

	private final TestObservationRegistry observationRegistry = TestObservationRegistry.create();

	private final StabilityAiApi stabilityAiApi = mock(StabilityAiApi.class);

	@BeforeEach
	void setUp() {
		this.observationRegistry.clear();

		var artifact = new StabilityAiApi.GenerateImageResponse.Artifacts(42L, "base64-encoded-image", "SUCCESS");
		when(this.stabilityAiApi.generateImage(any()))
			.thenReturn(new StabilityAiApi.GenerateImageResponse("success", List.of(artifact)));
	}

	@Test
	void observationForImageOperation() {
		StabilityAiImageOptions options = StabilityAiImageOptions.builder()
			.model(MODEL_NAME)
			.width(512)
			.height(512)
			.build();

		StabilityAiImageModel imageModel = new StabilityAiImageModel(this.stabilityAiApi, options,
				this.observationRegistry);

		ImageResponse imageResponse = imageModel
			.call(new ImagePrompt("A light cream colored mini golden doodle dog", options));

		assertThat(imageResponse.getResults()).hasSize(1);

		TestObservationRegistryAssert.assertThat(this.observationRegistry)
			.doesNotHaveAnyRemainingCurrentObservation()
			.hasObservationWithNameEqualTo(DefaultImageModelObservationConvention.DEFAULT_NAME)
			.that()
			.hasContextualNameEqualTo("image " + MODEL_NAME)
			.hasLowCardinalityKeyValue(LowCardinalityKeyNames.AI_OPERATION_TYPE.asString(),
					AiOperationType.IMAGE.value())
			.hasLowCardinalityKeyValue(LowCardinalityKeyNames.AI_PROVIDER.asString(), AiProvider.STABILITY_AI.value())
			.hasLowCardinalityKeyValue(LowCardinalityKeyNames.REQUEST_MODEL.asString(), MODEL_NAME)
			.hasHighCardinalityKeyValue(HighCardinalityKeyNames.REQUEST_IMAGE_SIZE.asString(), "512x512")
			.hasBeenStarted()
			.hasBeenStopped();
	}

	@Test
	void noObservationRecordedWithNoopRegistry() {
		StabilityAiImageOptions options = StabilityAiImageOptions.builder().model(MODEL_NAME).build();

		StabilityAiImageModel imageModel = new StabilityAiImageModel(this.stabilityAiApi, options);

		ImageResponse imageResponse = imageModel.call(new ImagePrompt("a cat", options));

		assertThat(imageResponse.getResults()).hasSize(1);
		TestObservationRegistryAssert.assertThat(this.observationRegistry).doesNotHaveAnyObservation();
	}

}
